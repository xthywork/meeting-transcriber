"""估算可同時轉錄的段數（batch size）。

同時轉錄段數 =（可用量 − 保留 − 權重）÷ 每段用量；PyTorch 峰值（peak_gib）≈ 權重 + 段數 × 每段用量（不含保留）
- 權重：權重檔 model.safetensors.index.json 記錄的總大小（0.9B，bf16 約 1.69 GiB）。
- 每段用量 = KV cache + 預填暫存：
  - KV cache：一次配置「輸入 + 最多輸出」個 token（見 kvcache.py），
    每個 token 2 × 層數 × KV heads × head_dim × 2 bytes（28 × 8 × 128 → 112 KiB）。
  - 輸入：音訊每秒 audio_tokens_per_second（12.5）個 token，
    另外每 time_marker_every_seconds（5）秒插入最多 4 位數的時間標記（每秒 0.8），共 13.3 token/秒。
  - 輸出：每秒音訊最多 OUTPUT_TOKENS_PER_SECOND 個 token（見下）。
  - 預填暫存：實測 4 種設定（3/5/10/15 分鐘一段）峰值比「權重 + KV」多 0.84~1.0 GiB，
    對應同批預填 3.2 萬~3.7 萬個 token，約 26~29 KiB/token，取 30 KiB。
- 保留：CUDA context 與 cuBLAS 工作區（torch 算不到）約 0.3~0.4 GiB，另留 0.3 GiB 給記憶體碎片。
  以剩餘空間估算時，CUDA context 已在剩餘空間中扣除，只保留記憶體碎片的 0.3 GiB。
"""
import json
from dataclasses import dataclass
from pathlib import Path

GIB = 2**30
BF16 = 2
# 每秒音訊最多輸出的 token 數（時間戳 + 說話人 + 文字）：實測每段最高 12.0，取 12.5。
# 超過此數量仍未結束即視為失敗，該段將重新轉錄或切半。
OUTPUT_TOKENS_PER_SECOND = 12.5
PREFILL_BYTES_PER_TOKEN = 30 * 1024
RESERVED_GIB = 0.6            # 以 -r 或顯示卡總量估算時
FREE_RESERVED_GIB = 0.3       # 以剩餘空間估算時（CUDA context 已扣除）


@dataclass(frozen=True)
class MemoryModel:
    weights_gib: float
    input_tokens_per_second: float
    kv_bytes_per_token: int
    context_tokens: int         # 模型一次最多處理的 token 數（輸入 + 輸出）

    @classmethod
    def from_model_dir(cls, model_dir: Path) -> "MemoryModel":
        index = json.loads((model_dir / "model.safetensors.index.json").read_text())
        text = json.loads((model_dir / "config.json").read_text())["text_config"]
        proc = json.loads((model_dir / "processor_config.json").read_text())
        marker = 4 / proc["time_marker_every_seconds"] if proc.get("enable_time_marker") else 0
        kv = 2 * text["num_hidden_layers"] * text["num_key_value_heads"] * text["head_dim"] * BF16
        return cls(index["metadata"]["total_size"] / GIB, proc["audio_tokens_per_second"] + marker, kv,
                   text["max_position_embeddings"])

    def max_new_tokens(self, seconds: float) -> int:
        return int(seconds * OUTPUT_TOKENS_PER_SECOND) + 64

    def input_tokens(self, seconds: float) -> int:
        return int(seconds * self.input_tokens_per_second) + 128      # 提示詞與特殊 token

    def per_segment_gib(self, seconds: float) -> float:
        n_in = self.input_tokens(seconds)
        kv = (n_in + self.max_new_tokens(seconds)) * self.kv_bytes_per_token
        return (kv + n_in * PREFILL_BYTES_PER_TOKEN) / GIB

    def batch_size(self, seconds: float, budget_gib: float, reserved_gib: float = RESERVED_GIB) -> int:
        """最長 seconds 秒的段在 budget_gib 內可同時轉錄的段數（連一段都容納不下時為 0）。"""
        free = budget_gib - reserved_gib - self.weights_gib
        return max(0, int(free / self.per_segment_gib(seconds)))

    def total_tokens(self, seconds: float) -> int:
        return self.input_tokens(seconds) + self.max_new_tokens(seconds)

    def max_seconds(self, budget_gib: float, reserved_gib: float = RESERVED_GIB) -> int:
        """budget_gib 內單獨轉錄一段時的最長秒數，且不超過模型長度上限。"""
        lo, hi = 0, 10**6
        while lo < hi:
            mid = (lo + hi + 1) // 2
            ok = self.batch_size(mid, budget_gib, reserved_gib) >= 1 and self.total_tokens(mid) <= self.context_tokens
            lo, hi = (mid, hi) if ok else (lo, mid - 1)
        return lo

    def peak_gib(self, seconds: float, batch: int) -> float:
        return self.weights_gib + batch * self.per_segment_gib(seconds)
