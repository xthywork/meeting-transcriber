"""從模型架構推算顯存用量，決定片段最長可以多長。

峰值 ≈ 權重 + 片段秒數 × 每秒用量：
- 權重：權重檔 model.safetensors.index.json 記錄的總大小（bf16 原樣載入）。
- 輸入長度：音訊每秒 12.5 個 token，另外每 2 秒插入一個 3 位數的時間標記（每秒 1.5 token）。
- KV cache：每個 token 存 K、V 兩份，每層 kv_heads × head_dim 個 bf16。
- 預填暫存：一次處理一層，最大的中間張量是 MLP 的 gate/up/乘積（3 × intermediate）、
  attention 的 q 與展開後的 k/v、輸出（4 × heads × head_dim），都是 bf16；
  加上 RMSNorm 轉成 float32 的兩份 hidden。
- 輸出：每秒音訊最多 OUTPUT_TOKENS_PER_SECOND 個 token（見下）。
預填時是「輸入 × (KV + 暫存)」，生成到最後是「(輸入 + 輸出) × KV」，取較大者。
片段長度另外受模型長度上限限制：(輸入 + 輸出) 不超過 max_position_embeddings 的 80%。
"""
import json
import math
from dataclasses import dataclass
from pathlib import Path

GIB = 2**30
BF16, FP32 = 2, 4

AUDIO_TOKENS_PER_SECOND = 12.5
TIME_MARKER_TOKENS_PER_SECOND = 1.5

# 每秒音訊最多輸出幾個 token：華語說話一般每秒 4~6 字、很快約 7~8 字，取 8；
# tokenizer 實測每字（含標點）平均 0.71、最高 0.83 token，取 1.0。超過就當成卡在重複迴圈。
OUTPUT_TOKENS_PER_SECOND = 8.0
MIN_OUTPUT_TOKENS = 256

# 模型一次最多處理 max_position_embeddings 個 token（輸入 + 輸出），超過訓練範圍輸出會失真；只用到 80%
CONTEXT_USAGE = 0.8

# torch 計算不到的部分：CUDA context 與 cuBLAS 工作區約 0.3~0.4 GiB，另留 0.3 GiB 給記憶體碎片
RESERVED_GIB = 0.6


def max_new_tokens(seconds: float) -> int:
    return max(MIN_OUTPUT_TOKENS, int(seconds * OUTPUT_TOKENS_PER_SECOND + 0.5))


@dataclass(frozen=True)
class MemoryModel:
    weights_gib: float
    gib_per_second: float
    context_seconds: float      # 模型長度上限允許的最長片段

    @classmethod
    def from_model_dir(cls, model_dir: Path) -> "MemoryModel":
        index = json.loads((model_dir / "model.safetensors.index.json").read_text())
        lm = json.loads((model_dir / "config.json").read_text())["language_config"]
        layers, hidden = lm["num_hidden_layers"], lm["hidden_size"]
        heads, kv_heads, head_dim = lm["num_attention_heads"], lm["num_key_value_heads"], lm["head_dim"]

        kv_per_token = 2 * layers * kv_heads * head_dim * BF16
        act_per_token = (3 * lm["intermediate_size"] + 4 * heads * head_dim) * BF16 + 2 * hidden * FP32
        in_per_second = AUDIO_TOKENS_PER_SECOND + TIME_MARKER_TOKENS_PER_SECOND
        prefill = in_per_second * (kv_per_token + act_per_token)
        decode = (in_per_second + OUTPUT_TOKENS_PER_SECOND) * kv_per_token
        context = CONTEXT_USAGE * lm["max_position_embeddings"] / (in_per_second + OUTPUT_TOKENS_PER_SECOND)
        return cls(index["metadata"]["total_size"] / GIB, max(prefill, decode) / GIB, context)

    def peak_gib(self, seconds: float) -> float:
        return self.weights_gib + seconds * self.gib_per_second

    def max_seconds(self, budget_gib: float) -> float:
        """一個片段最長幾秒：顯存（扣掉保留量）與模型長度上限的 80% 取小；放不下模型回傳 0。"""
        by_vram = max(0.0, (budget_gib - RESERVED_GIB - self.weights_gib) / self.gib_per_second)
        return min(by_vram, self.context_seconds)


# 預設每段長度：以實測過的 RTX 3060 12 GB（torch 可用 11.63 GiB）每段 240 秒為基準。
# 顯存越多段落可以越長，但邊際效應遞減：可放的最長片段每翻倍，預設長度只多 25%。
REFERENCE_VRAM_GIB = 11.63
REFERENCE_SECONDS = 240
GROWTH_PER_DOUBLING = 1.25


def default_segment_seconds(mem: MemoryModel, limit: float) -> float:
    """依「最長可放幾秒」推算預設每段長度（還沒扣掉切點移動範圍）。"""
    ratio = limit / mem.max_seconds(REFERENCE_VRAM_GIB)
    return REFERENCE_SECONDS * ratio ** math.log2(GROWTH_PER_DOUBLING)
