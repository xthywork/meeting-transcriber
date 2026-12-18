"""將 Transformers 的 KV cache 改為原地寫入，避免每一步整段複製。

Transformers 預設的 DynamicLayer 每產生一個 token 就以 torch.cat 複製整段 KV，
同時轉錄的段數越多、前文越長，速度下降越明顯。此處改為一次配置足夠空間（CAPACITY = 輸入 + 最多輸出），
之後原地寫入並回傳已使用部分的 view；仍可使用 flash attention，多段同時轉錄時每一步的時間幾乎不變。
在 RTX 3060（每段 15 分鐘、同時 3 段）上，每步由 45.9 ms 降至 22.6 ms，吞吐量由 65 提升至 133 token/秒。
"""
import transformers
from transformers.cache_utils import DynamicLayer

CAPACITY = 0     # 每次 generate 前設定；0 表示長度未知，此時預留 1.5 倍
ALIGN = 64       # 預留長度取整到 64 的倍數（每段最多多用約 7 MB）


def _update(self, key_states, value_states, *args, **kwargs):
    if not self.is_initialized:
        self.lazy_initialization(key_states, value_states)
        self._used, self._k, self._v = 0, None, None
    need = self._used + key_states.shape[-2]
    if self._k is None or need > self._k.shape[-2]:
        cap = max(need, CAPACITY) if CAPACITY else int(need * 1.5) + 1024
        cap = -(-cap // ALIGN) * ALIGN      # 長度不是 8 的倍數時，加速解碼的注意力矩陣乘法會改用很慢的 kernel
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
    """替換 DynamicLayer.update；Transformers 介面不符時直接報錯，避免效能下降或結果錯誤。"""
    major = int(transformers.__version__.split(".")[0])
    if major != 5 or not all(hasattr(DynamicLayer, a) for a in ("lazy_initialization", "get_seq_length")):
        raise RuntimeError(f"KV cache 修改僅支援 Transformers 5.x（目前為 {transformers.__version__}）")
    DynamicLayer.update = _update
