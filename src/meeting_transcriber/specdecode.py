"""推測解碼：先猜接下來幾個 token，一次驗證多個位置，猜對幾個就前進幾個。

每產生一個 token 都要把整段錄音的 KV 從顯示記憶體讀一遍，這是解碼最花時間的地方；
同一次讀取順便驗證 Q 個位置，成本只多約一成。候選取自該段自己已輸出的內容：
找出最後 NG→1 個 token 上次出現的位置，取其後的 Q-1 個 token（時間戳、說話人標記與常見詞句重複性高）。
每個位置最後留下的一定是模型自己選的 token（貪婪解碼），猜測只決定一輪能確認幾個；
理論上與逐一解碼相同，實際上一次算多個位置的浮點運算順序不同，偶爾在兩個 token 幾乎同分時選到另一個。

計算沿用 graphdecode 的合併運算與 CUDA Graph，差別在每列有自己的位置（各段猜對的數量不同），
每輪回到 CPU 一次：截斷結束記號與輸出上限、移出已結束的段、產生下一輪的候選。
只支援 repetition penalty 1.0；重新轉錄（penalty ≠ 1）由呼叫端改用 graphdecode。
"""
import torch
import torch.nn.functional as F

from .graphdecode import BUCKET, _fuse_weights, _pad

Q = 4               # 每輪驗證的位置數：已確認的最後一個 token + 3 個候選（實測 Q=8 多花的時間大於多猜到的）
NG = 8              # 比對候選時最長看最後幾個 token
# 只剩一個輸出位置時，這輪仍會從 L + limit - 2 開始寫 Q 個 KV，避免多個候選寫到同一位置。
KV_EXTRA = Q - 2


class Drafter:
    """一段的輸出紀錄與 n-gram 索引：每個長度 1..NG 的片段記住它最近一次出現後的位置。"""

    def __init__(self):
        self.tokens: list[int] = []
        self._indexed = 0                               # 已建立索引的結束位置
        self._last = [dict() for _ in range(NG + 1)]    # _last[k][最後 k 個 token] = 其後一個位置

    def extend(self, toks: list[int]):
        h = self.tokens
        h.extend(toks)
        while self._indexed < len(h) - 1:               # 只索引後面還有 token 的片段
            e = self._indexed + 1
            for k in range(1, min(NG, e) + 1):
                self._last[k][tuple(h[e - k:e])] = e
            self._indexed = e

    def draft(self, n: int) -> list[int]:
        """以最長的相符片段為準，回傳其後最多 n 個 token；沒有相符片段時回傳空串列。"""
        h, i = self.tokens, len(self.tokens)
        for k in range(min(NG, i), 0, -1):
            e = self._last[k].get(tuple(h[i - k:i]))
            if e is not None:
                return h[e:min(e + n, i)]
        return []


def take(preds: list[int], accepted: int, eos: set[int], room: int) -> tuple[list[int], bool]:
    """一輪確認的 token：preds 為模型在各位置選的 token，前 accepted 個有效。
    遇到結束記號即停（包含該記號），不超過輸出剩餘空間 room。回傳 (token, 是否結束)。"""
    toks = preds[:min(accepted, room)]
    for k, t in enumerate(toks):
        if t in eos:
            return toks[:k + 1], True
    return toks, len(toks) == room


@torch.inference_mode()
def generate(model, inputs, max_new_tokens: int, eos: set[int], penalty: float = 1.0) -> torch.Tensor:
    """回傳 [batch, 實際長度] 的輸出 token（不含輸入），結束後以 pad 補齊。"""
    if penalty != 1.0:
        raise ValueError("推測解碼只支援 repetition penalty 1.0")
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens 必須為正數")
    lm = model.model.language_model
    layers = lm.layers
    input_ids = inputs["input_ids"]
    B, L = input_ids.shape
    dev = input_ids.device

    out = model(**inputs, use_cache=True, logits_to_keep=1)
    first = out.logits[:, -1].float().argmax(-1)
    if max_new_tokens == 1:
        return first[:, None]
    kv = [(layer._k, layer._v) for layer in out.past_key_values.layers]
    for K, V in kv:             # 預留空間未初始化，可能含 NaN；注意力權重為 0 時 0 × NaN 仍是 NaN
        K[:, :, L:].zero_()
        V[:, :, L:].zero_()
    cap = kv[0][0].shape[2]
    need = L + max_new_tokens + KV_EXTRA
    if cap < need:
        raise RuntimeError(f"KV 預留空間不足：{cap} < {need}")
    del out
    pad = _pad(model)

    # 靜態緩衝區：graph 只讀寫這些張量
    ids = torch.full((B, Q), pad, dtype=torch.long, device=dev)     # [已確認的最後一個 token, 候選…]
    ids[:, 0] = first
    dlen = torch.zeros(B, dtype=torch.long, device=dev)             # 各列的候選數
    pos = torch.full((B,), L, dtype=torch.long, device=dev)         # ids[:, 0] 的位置（其 KV 尚未寫入）
    pred = torch.zeros(B, Q, dtype=torch.long, device=dev)          # 模型在各位置選的 token
    adv = torch.zeros(B, dtype=torch.long, device=dev)              # 本輪確認的 token 數
    offs = torch.arange(Q, device=dev)
    ar = torch.arange(cap, device=dev)

    cfg = lm.config
    nh, nkv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    hidden, inter = cfg.hidden_size, cfg.intermediate_size
    rep, half, nqk = nh // nkv, hd // 2, (nh + nkv) * hd
    scale = layers[0].self_attn.scaling
    eps = layers[0].input_layernorm.variance_epsilon
    fused = _fuse_weights(model)

    def one_step(b, S):
        """前 b 列各驗證 Q 個位置並前進（還在轉錄的段固定放在前 b 列）。"""
        ids_, pos_, dl = ids[:b], pos[:b], dlen[:b]
        P = pos_[:, None] + offs                                      # [b, Q]
        x = lm.embed_tokens(ids_).view(b * Q, hidden)
        cos, sin = lm.rotary_emb(x[None], P)
        cos = cos.view(b, Q, 1, hd)
        sin = torch.cat((-sin[..., :half], sin[..., half:]), -1).view(b, Q, 1, hd)   # rotate_half 的正負號併入 sin
        bias = torch.zeros(b, Q, S, device=dev).masked_fill_(ar[:S] > P[:, :, None], float("-inf"))
        bias = bias.view(b, 1, Q, 1, S).expand(b, nkv, Q, rep, S).reshape(b * nkv, Q * rep, S)
        rows = torch.arange(b, device=dev)[:, None].expand(b, Q)
        for (K, V), f in zip(kv, fused):
            K, V = K[:b], V[:b]
            h = F.rms_norm(x, (hidden,), f.ln1, eps)
            qkv = F.linear(h, f.wqkv)
            qk = F.rms_norm(qkv[:, :nqk].view(b, Q, nh + nkv, hd), (hd,), None, eps) * f.qk_norm
            qk = torch.addcmul(qk * cos, qk.roll(half, -1), sin)
            # 猜錯位置寫入的 KV 在下一輪會被覆寫，之前不會被讀到（遮罩只看到各自位置以前）
            K[rows, :, P] = qk[:, :, nh:]
            V[rows, :, P] = qkv[:, nqk:].view(b, Q, nkv, hd)
            # 同一組 KV 對應的 Q × rep 個 query 一起計算（同 graphdecode，分數以 float32 輸出）
            q = qk[:, :, :nh].reshape(b, Q, nkv, rep, hd).permute(0, 2, 1, 3, 4).reshape(b * nkv, Q * rep, hd)
            w = torch.baddbmm(bias, q, K[:, :, :S].flatten(0, 1).transpose(1, 2), alpha=scale,
                              out_dtype=torch.float32)
            o = torch.bmm(w.softmax(-1).to(x.dtype), V[:, :, :S].flatten(0, 1))
            o = o.view(b, nkv, Q, rep, hd).permute(0, 2, 1, 3, 4).reshape(b * Q, nh * hd)
            x = torch.addmm(x, o, f.wo.t())
            gu = F.linear(F.rms_norm(x, (hidden,), f.ln2, eps), f.wgu)
            x = torch.addmm(x, F.silu(gu[:, :inter]) * gu[:, inter:], f.wd.t())
        logits = F.linear(F.rms_norm(x, (hidden,), lm.norm.weight, eps), model.lm_head.weight)
        pr = logits.float().argmax(-1).view(b, Q)
        # 第 k 個候選被採用的條件：前面的候選都對，且模型在前一個位置選的正是它
        match = (pr[:, :-1] == ids_[:, 1:]) & (offs[:-1] < dl[:, None])
        a = match.int().cumprod(1).sum(1) + 1
        pred[:b].copy_(pr)
        adv[:b].copy_(a)
        ids_[:, 0] = pr.gather(1, (a - 1)[:, None]).squeeze(1)       # 下一輪從最後確認的 token 開始
        pos_.add_(a)

    graphs = {}
    pool = torch.cuda.graph_pool_handle()

    def graph_for(b, S):
        if (b, S) not in graphs:
            # 先在側流跑一次暖機（會實際前進一輪，之後倒回）
            snap = (ids.clone(), pos.clone())
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                one_step(b, S)
            torch.cuda.current_stream().wait_stream(s)
            ids.copy_(snap[0]); pos.copy_(snap[1])
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool):
                one_step(b, S)
            ids.copy_(snap[0]); pos.copy_(snap[1])
            graphs[(b, S)] = g
        return graphs[(b, S)]

    drafters = [Drafter() for _ in range(B)]
    first_tokens = first.tolist()
    done = [t in eos for t in first_tokens]
    for d, t in zip(drafters, first_tokens):
        d.extend([t])
    rows = list(range(B))       # 第 i 列目前是原本的第 rows[i] 段
    act = B                     # 還在轉錄的段數（固定放在前 act 列）
    host_ids = torch.full((B, Q - 1), pad, dtype=torch.long).pin_memory()
    host_dlen = torch.zeros(B, dtype=torch.long).pin_memory()

    while True:
        # 移除已結束的段：把最後一列搬到它的位置
        # 舊段數的 graph 不在此刪除：同一記憶體池的 graph 全部刪除後再錄新的，PyTorch 會出錯
        for j in reversed([i for i in range(act) if done[rows[i]]]):
            last = act - 1
            if j != last:
                written = L + len(drafters[rows[last]].tokens) - 1
                for K, V in kv:
                    K[j, :, :written].copy_(K[last, :, :written])
                    V[j, :, :written].copy_(V[last, :, :written])
                for t in (ids, pos, dlen):
                    t[j] = t[last]
                rows[j] = rows[last]
            act -= 1
        if act == 0:
            break
        longest = 0
        for i in range(act):
            d = drafters[rows[i]]
            guess = d.draft(Q - 1)
            host_dlen[i] = len(guess)
            if guess:
                host_ids[i, :len(guess)] = torch.tensor(guess)
            longest = max(longest, len(d.tokens))
        ids[:act, 1:].copy_(host_ids[:act], non_blocking=True)
        dlen[:act].copy_(host_dlen[:act], non_blocking=True)
        S = min(cap, -(-(L + longest - 1 + Q) // BUCKET) * BUCKET)   # 涵蓋本輪所有位置的最小 bucket
        graph_for(act, S).replay()
        res = torch.cat((pred[:act], adv[:act, None]), 1).tolist()   # 每輪同步一次
        for i in range(act):
            d = drafters[rows[i]]
            toks, done[rows[i]] = take(res[i][:Q], res[i][Q], eos, max_new_tokens - len(d.tokens))
            d.extend(toks)
    torch.cuda.synchronize()
    graphs.clear()
    n = max(len(d.tokens) for d in drafters)
    result = torch.full((B, n), pad, dtype=torch.long)
    for r, d in enumerate(drafters):
        result[r, :len(d.tokens)] = torch.tensor(d.tokens)
    return result.to(dev)
