"""以 CUDA Graph 執行貪婪解碼。

原本每產生一個 token，Python 要對 GPU 下達約 1,400 個指令，每步約 22 ms 都花在 CPU 下指令。
這裡把一步解碼錄成 CUDA Graph，之後每步只需重播一次。
prefill 仍用原本的 forward，KV 寫在 kvcache.py 預先配置好的空間；
注意力只讀到目前長度所在的區間（每 BUCKET 個 token 一張 graph），避免每步讀完整個預留空間。
graph 在每批轉錄時當場錄製（每張數十毫秒），不需事先編譯。
同批中已結束的段會移出計算（把最後一段搬到它的位置），之後每步只讀還在轉錄的段的 KV。
每一步盡量使用合併過的運算（RMSNorm、q/k/v 與 gate/up 合併為一次矩陣乘法、縮放與遮罩併入注意力分數的
矩陣乘法、殘差併入輸出投影），每層的 GPU 指令由約 50 個減為約 20 個。
預設使用 specdecode 推測解碼；以 -d graph（或 MTT_DECODE=graph）改用本模組逐步解碼，-d hf 改用 Transformers 的 generate。
模型結構或預設生成設定與這裡手寫的計算不符時（見 unsupported_reason），一律改用 Transformers 的 generate；
升級 Transformers、PyTorch 或更換模型後，需比對兩者的速度與輸出。
"""
from types import SimpleNamespace

import torch
import torch.nn.functional as F

BUCKET = 1024
CHECK_EVERY = 32        # 每隔幾步回到 CPU 檢查有沒有段已結束
# 模型預設生成設定中，手寫解碼已照做或不影響結果的項目；出現其他項目即改用 Transformers 的 generate
_GENERATION_KEYS = {"bos_token_id", "eos_token_id", "pad_token_id", "max_new_tokens", "max_length",
                    "transformers_version", "_from_model_config"}


def unsupported_reason(text_config, generation_config) -> str | None:
    """模型結構或預設生成設定與手寫解碼不符時回傳原因；相符時回傳 None。
    不符時若照樣使用，可能不報錯卻算出錯誤的結果，因此改用 Transformers 的 generate。"""
    c = text_config
    rope = getattr(c, "rope_parameters", None) or {}
    layer_types = getattr(c, "layer_types", None) or []
    for ok, reason in (
        (c.model_type == "qwen3", f"文字模型為 {c.model_type}，預期為 qwen3"),
        (rope.get("rope_type", "default") == "default", f"位置編碼類型為 {rope.get('rope_type')}"),
        (not getattr(c, "attention_bias", False), "注意力層含 bias"),
        (not getattr(c, "mlp_bias", False), "MLP 含 bias"),
        (not getattr(c, "use_sliding_window", False) and all(t == "full_attention" for t in layer_types),
         "使用滑動視窗注意力"),
        (c.hidden_act == "silu", f"激活函數為 {c.hidden_act}"),
        (c.num_attention_heads % c.num_key_value_heads == 0, "注意力 head 數無法對應 KV head 數"),
    ):
        if not ok:
            return reason
    extra = sorted(set(generation_config.to_diff_dict()) - _GENERATION_KEYS)
    if extra:
        return "模型的預設生成設定含 " + "、".join(extra)
    return None


@torch.inference_mode()
def generate(model, inputs, max_new_tokens: int, eos: set[int], penalty: float = 1.0) -> torch.Tensor:
    """回傳 [batch, 實際步數] 的輸出 token（不含輸入），與 model.generate 貪婪解碼相同。"""
    lm = model.model.language_model
    layers = lm.layers
    input_ids = inputs["input_ids"]
    B, L = input_ids.shape
    dev = input_ids.device

    out = model(**inputs, use_cache=True, logits_to_keep=1)
    cache = out.past_key_values
    kv = [(layer._k, layer._v) for layer in cache.layers]
    for K, V in kv:             # 預留空間未初始化，可能含 NaN；注意力權重為 0 時 0 × NaN 仍是 NaN
        K[:, :, L:].zero_()
        V[:, :, L:].zero_()
    cap = kv[0][0].shape[2]
    if cap < L + max_new_tokens:
        raise RuntimeError(f"KV 預留空間不足：{cap} < {L + max_new_tokens}")

    vocab = out.logits.shape[-1]
    eos_t = torch.tensor(sorted(eos), device=dev)
    use_penalty = penalty != 1.0
    seen = torch.zeros(B, vocab, dtype=torch.bool, device=dev)
    if use_penalty:
        seen.scatter_(1, input_ids, True)

    def pick(logits, seen):
        logits = logits.float()
        if use_penalty:
            logits = torch.where(seen, torch.where(logits < 0, logits * penalty, logits / penalty), logits)
        nxt = logits.argmax(-1)
        if use_penalty:
            seen.scatter_(1, nxt[:, None], True)
        return nxt

    # 靜態緩衝區：graph 只讀寫這些張量
    pad = _pad(model)
    tokens = torch.full((B, max_new_tokens), pad, dtype=torch.long, device=dev)
    result = tokens.clone()                                         # 依原本的順序存放已結束段的輸出
    tok = pick(out.logits[:, -1], seen)
    tokens[:, 0] = tok
    finished = torch.isin(tok, eos_t)
    pos = torch.tensor([L], dtype=torch.long, device=dev)          # 下一個要寫入的位置
    step = torch.tensor([1], dtype=torch.long, device=dev)         # 下一個輸出寫到 tokens 的哪一欄
    ar = torch.arange(cap, device=dev)
    del out

    cfg = lm.config
    nh, nkv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    hidden, inter = cfg.hidden_size, cfg.intermediate_size
    rep, half, nqk = nh // nkv, hd // 2, (nh + nkv) * hd
    scale = layers[0].self_attn.scaling
    eps = layers[0].input_layernorm.variance_epsilon
    fused = _fuse_weights(model)

    def one_step(b, S):
        """前 b 段前進一步（還在轉錄的段固定放在前 b 列）。"""
        tok_, fin_, tokens_, seen_ = tok[:b], finished[:b], tokens[:b], seen[:b]
        x = lm.embed_tokens(tok_)                                     # [b, hidden]
        cos, sin = lm.rotary_emb(x[:, None], pos[None, :])
        cos = cos.view(1, 1, hd)
        sin = torch.cat((-sin[..., :half], sin[..., half:]), -1).view(1, 1, hd)   # rotate_half 的正負號併入 sin
        bias = torch.zeros(S, device=dev).masked_fill_(ar[:S] > pos, float("-inf"))
        bias = bias.view(1, 1, S).expand(b * nkv, rep, S)             # 只看已寫入的位置
        for (K, V), f in zip(kv, fused):
            K, V = K[:b], V[:b]
            h = F.rms_norm(x, (hidden,), f.ln1, eps)
            qkv = F.linear(h, f.wqkv)                                 # q、k、v 一次算完
            qk = F.rms_norm(qkv[:, :nqk].view(b, nh + nkv, hd), (hd,), None, eps) * f.qk_norm
            qk = torch.addcmul(qk * cos, qk.roll(half, -1), sin)      # 旋轉位置編碼（q、k 一起）
            K.index_copy_(2, pos, qk[:, nh:, None])
            V.index_copy_(2, pos, qkv[:, nqk:].view(b, nkv, 1, hd))
            # 同一組 KV 對應的 rep 個 query head 視為 rep 個 query 位置，免去複製 KV；
            # 分數以 float32 輸出（bf16 在分數數百時誤差可達 2，會改變輸出），縮放與遮罩一併算入
            w = torch.baddbmm(bias, qk[:, :nh].reshape(b * nkv, rep, hd),
                              K[:, :, :S].flatten(0, 1).transpose(1, 2), alpha=scale, out_dtype=torch.float32)
            o = torch.bmm(w.softmax(-1).to(x.dtype), V[:, :, :S].flatten(0, 1))
            x = torch.addmm(x, o.view(b, nh * hd), f.wo.t())          # 輸出投影 + 殘差
            gu = F.linear(F.rms_norm(x, (hidden,), f.ln2, eps), f.wgu)
            x = torch.addmm(x, F.silu(gu[:, :inter]) * gu[:, inter:], f.wd.t())
        logits = F.linear(F.rms_norm(x, (hidden,), lm.norm.weight, eps), model.lm_head.weight)
        nxt = pick(logits, seen_)
        nxt = torch.where(fin_, nxt.new_full((), pad), nxt)
        tokens_.index_copy_(1, step, nxt[:, None])
        fin_.logical_or_(torch.isin(nxt, eos_t))
        tok_.copy_(nxt)
        pos.add_(1)
        step.add_(1)

    graphs = {}
    pool = torch.cuda.graph_pool_handle()

    def graph_for(b, S):
        if (b, S) not in graphs:
            # 先在側流跑一次暖機（會實際前進一步，之後倒回）
            snap = (tok.clone(), pos.clone(), step.clone(), finished.clone(),
                    seen.clone() if use_penalty else None)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                one_step(b, S)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            _restore(snap, tok, pos, step, finished, seen)
            with torch.cuda.graph(g, pool=pool):
                one_step(b, S)
            _restore(snap, tok, pos, step, finished, seen)
            graphs[(b, S)] = g
        return graphs[(b, S)]

    rows = list(range(B))       # 第 i 列目前是原本的第 rows[i] 段
    act = B                     # 還在轉錄的段數（固定放在前 act 列）

    def compact(written):
        """把已結束的段移出：輸出存到 result，再把最後一列搬到它的位置。written 為已寫入的 KV 長度。"""
        nonlocal act
        done = [i for i, f in enumerate(finished[:act].tolist()) if f]
        for j in reversed(done):
            result[rows[j]] = tokens[j]
            last = act - 1
            if j != last:
                for K, V in kv:
                    K[j, :, :written].copy_(K[last, :, :written])
                    V[j, :, :written].copy_(V[last, :, :written])
                for t in (tok, finished, tokens, seen):
                    t[j] = t[last]
                rows[j] = rows[last]
            act -= 1
        # 舊段數的 graph 不在此刪除：同一記憶體池的 graph 全部刪除後再錄新的，PyTorch 會出錯
        return act == 0

    n = 1
    while n < max_new_tokens:
        S = min(cap, -(-(L + n + 1) // BUCKET) * BUCKET)            # 涵蓋位置 0..L+n 的最小 bucket
        graph_for(act, S).replay()
        n += 1
        if n % CHECK_EVERY == 0 and compact(L + n - 1):
            break
    torch.cuda.synchronize()
    for i in range(act):
        result[rows[i]] = tokens[i]
    graphs.clear()
    return result[:, :n]


def _restore(snap, tok, pos, step, finished, seen):
    t, p, s, f, sn = snap
    tok.copy_(t); pos.copy_(p); step.copy_(s); finished.copy_(f)
    if sn is not None:
        seen.copy_(sn)


def _fuse_weights(model):
    """每層的 q/k/v 與 gate/up 權重各合併成一個矩陣；原本的權重改為其中一段的 view，不多占顯示記憶體。"""
    if getattr(model, "_mtt_fused", None) is not None:
        return model._mtt_fused
    fused = []
    with torch.inference_mode(False), torch.no_grad():
        for layer in model.model.language_model.layers:
            a, m = layer.self_attn, layer.mlp
            wqkv = _merge(a.q_proj, a.k_proj, a.v_proj)
            wgu = _merge(m.gate_proj, m.up_proj)
            nh = a.q_proj.weight.shape[0] // a.head_dim
            nkv = a.k_proj.weight.shape[0] // a.head_dim
            qk_norm = torch.cat((a.q_norm.weight.expand(nh, -1), a.k_norm.weight.expand(nkv, -1)))
            fused.append(SimpleNamespace(
                ln1=layer.input_layernorm.weight, wqkv=wqkv, qk_norm=qk_norm, wo=a.o_proj.weight,
                ln2=layer.post_attention_layernorm.weight, wgu=wgu, wd=m.down_proj.weight))
    model._mtt_fused = fused
    return fused


def _merge(*linears):
    merged = torch.cat([lin.weight for lin in linears])
    start = 0
    for lin in linears:
        n = lin.weight.shape[0]
        lin.weight = torch.nn.Parameter(merged[start:start + n], requires_grad=False)
        start += n
    return merged


def _pad(model):
    p = model.generation_config.pad_token_id
    return p if p is not None else model.config.text_config.pad_token_id

