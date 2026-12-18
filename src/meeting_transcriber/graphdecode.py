"""以 CUDA Graph 執行貪婪解碼（實驗中）。

原本每產生一個 token，Python 要對 GPU 下達約 1,400 個指令，每步約 22 ms 都花在 CPU 下指令。
這裡把一步解碼錄成 CUDA Graph，之後每步只需重播一次。
prefill 仍用原本的 forward，KV 寫在 kvcache.py 預先配置好的空間；
注意力只讀到目前長度所在的區間（每 BUCKET 個 token 一張 graph），避免每步讀完整個預留空間。
"""
import os
import torch

BUCKET = 1024
CHECK_EVERY = 32
EAGER = bool(os.environ.get("GRAPHDECODE_EAGER"))        # 每隔幾步回到 CPU 檢查是否全部結束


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

    def pick(logits):
        logits = logits.float()
        if use_penalty:
            logits = torch.where(seen, torch.where(logits < 0, logits * penalty, logits / penalty), logits)
        nxt = logits.argmax(-1)
        if use_penalty:
            seen.scatter_(1, nxt[:, None], True)
        return nxt

    # 靜態緩衝區：graph 只讀寫這些張量
    tokens = torch.zeros(B, max_new_tokens, dtype=torch.long, device=dev)
    tok = pick(out.logits[:, -1])
    tokens[:, 0] = tok
    finished = torch.isin(tok, eos_t)
    pos = torch.tensor([L], dtype=torch.long, device=dev)          # 下一個要寫入的位置
    step = torch.tensor([1], dtype=torch.long, device=dev)         # 下一個輸出寫到 tokens 的哪一欄
    ar = torch.arange(cap, device=dev)
    del out

    nh, nkv = lm.config.num_attention_heads, lm.config.num_key_value_heads
    hd = lm.config.head_dim
    rep = nh // nkv
    scale = layers[0].self_attn.scaling

    def one_step(S):
        x = lm.embed_tokens(tok)[:, None, :]
        cos, sin = lm.rotary_emb(x, pos[None, :])
        cos, sin = cos[:, None], sin[:, None]                       # [1,1,1,hd]
        mask = (ar[:S] < pos + 1)[None, None, None, :]              # 只看已寫入的位置
        for layer, (K, V) in zip(layers, kv):
            a = layer.self_attn
            h = layer.input_layernorm(x)
            q = a.q_norm(a.q_proj(h).view(B, 1, nh, hd)).transpose(1, 2)
            k = a.k_norm(a.k_proj(h).view(B, 1, nkv, hd)).transpose(1, 2)
            v = a.v_proj(h).view(B, 1, nkv, hd).transpose(1, 2)
            q = q * cos + _rotate_half(q) * sin
            k = k * cos + _rotate_half(k) * sin
            K.index_copy_(2, pos, k)
            V.index_copy_(2, pos, v)
            # 同一組 KV 對應的 rep 個 query head 視為 rep 個 query 位置，免去複製 KV
            # 分數以 float32 輸出（bf16 在分數數百時誤差可達 2，會改變輸出）
            w = torch.bmm(q.reshape(B * nkv, rep, hd), K[:, :, :S].flatten(0, 1).transpose(1, 2),
                          out_dtype=torch.float32).view(B, nkv, rep, S)
            w = (w * scale).masked_fill_(~mask, float("-inf")).softmax(-1).to(q.dtype)
            o = torch.matmul(w, V[:, :, :S])
            x = x + a.o_proj(o.reshape(B, 1, nh * hd))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        nxt = pick(model.lm_head(lm.norm(x))[:, 0])
        nxt = torch.where(finished, nxt.new_full((), _pad(model)), nxt)
        tokens.index_copy_(1, step, nxt[:, None])
        finished.logical_or_(torch.isin(nxt, eos_t))
        tok.copy_(nxt)
        pos.add_(1)
        step.add_(1)

    graphs = {}
    pool = torch.cuda.graph_pool_handle()

    def graph_for(S):
        if S not in graphs:
            # 先在側流跑一次暖機（會實際前進一步，之後倒回）
            snap = (tok.clone(), pos.clone(), step.clone(), finished.clone(),
                    seen.clone() if use_penalty else None)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                one_step(S)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            _restore(snap, tok, pos, step, finished, seen)
            with torch.cuda.graph(g, pool=pool):
                one_step(S)
            _restore(snap, tok, pos, step, finished, seen)
            graphs[S] = g
        return graphs[S]

    n = 1
    while n < max_new_tokens:
        S = min(cap, -(-(L + n + 1) // BUCKET) * BUCKET)            # 涵蓋位置 0..L+n 的最小 bucket
        if EAGER:
            one_step(S)
        else:
            graph_for(S).replay()
        n += 1
        if n % CHECK_EVERY == 0 and bool(finished.all()):
            break
    torch.cuda.synchronize()
    graphs.clear()
    return tokens[:, :n]


def _restore(snap, tok, pos, step, finished, seen):
    t, p, s, f, sn = snap
    tok.copy_(t); pos.copy_(p); step.copy_(s); finished.copy_(f)
    if sn is not None:
        seen.copy_(sn)


def _rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def _pad(model):
    p = model.generation_config.pad_token_id
    return p if p is not None else model.config.text_config.pad_token_id
