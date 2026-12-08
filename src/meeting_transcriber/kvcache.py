"""讓 Transformers 的 KV cache 原地寫入，不再每步整段複製。

Transformers 預設的 DynamicLayer 每產生一個 token 就用 torch.cat 把整段 KV 複製一次，
同時跑的段數越多、前文越長越慢，並行幾段就慢幾倍。改成一次配置好空間（CAPACITY = 輸入 + 最多輸出），
之後原地寫入、回傳已使用部分的 view：仍能用 flash attention，並行多段時每一步的時間幾乎不變。
實測（RTX 3060、每段 15 分鐘、一次 3 段）：每步 45.9 → 22.6 ms，總吞吐 65 → 133 token/秒。
"""
import transformers
from transformers.cache_utils import DynamicLayer

CAPACITY = 0     # 每次 generate 前設定；0 表示不知道長度，就多留 1.5 倍


def _update(self, key_states, value_states, *args, **kwargs):
    if not self.is_initialized:
        self.lazy_initialization(key_states, value_states)
        self._used, self._k, self._v = 0, None, None
    need = self._used + key_states.shape[-2]
    if self._k is None or need > self._k.shape[-2]:
        cap = max(need, CAPACITY) if CAPACITY else int(need * 1.5) + 1024
        b, h, _, d = key_states.shape
        k = key_states.new_empty(b, h, cap, d)
        v = value_states.new_empty(b, h, cap, value_states.shape[-1])
        if self._used:
            k[:, :, :self._used].copy_(self._k[:, :, :self._used])
            v[:, :, :self._used].copy_(self._v[:, :, :self._used])
        self._k, self._v = k, v
    self._k[:, :, self._used:need].copy_(key_states)
    self._v[:, :, self._used:need].copy_(value_states)
    self._used = need
    self.keys, self.values = self._k[:, :, :need], self._v[:, :, :need]
    return self.keys, self.values


def install():
    """替換 DynamicLayer.update；Transformers 介面不符時直接報錯，不默默變慢或算錯。"""
    major = int(transformers.__version__.split(".")[0])
    if major != 5 or not all(hasattr(DynamicLayer, a) for a in ("lazy_initialization", "get_seq_length")):
        raise RuntimeError(f"KV cache 修改只在 Transformers 5.x 驗證過（目前 {transformers.__version__}）")
    DynamicLayer.update = _update
