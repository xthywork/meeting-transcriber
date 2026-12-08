"""載入 MOSS-Audio、轉錄單一片段，壞掉時自動補救。"""
import gc
import re

import numpy as np
import torch
from torch import nn

from .audio import SAMPLE_RATE, fmt_time, quietest_split
from .moss.modeling import MossAudioModel
from .memory import max_new_tokens
from .moss.processing import MossAudioProcessor

# 官方使用說明的轉錄提示詞：輸出一整段連續文字（有標點、沒有時間戳）。
PROMPT = "请转录这段音频。"
REPETITION_PENALTY = 1.0      # 不加懲罰，標點最多
RETRY_REPETITION_PENALTY = 1.05   # 卡住時改用；1.1 會讓標點幾乎消失
MAX_SPLIT_DEPTH = 2


class _LastTokenLMHead(nn.Module):
    """預填時只算最後一個位置的 logits（整段序列 × 15 萬詞彙會多吃 2~3 GB 顯存）。"""

    def __init__(self, head: nn.Linear):
        super().__init__()
        self.head = head

    def forward(self, hidden_states):
        return self.head(hidden_states[:, -1:, :])


def failure_reason(text: str, hit_limit: bool) -> str | None:
    """判斷轉錄是否壞掉，回傳原因；沒壞回傳 None。"""
    if hit_limit:
        return "輸出用完上限（卡在重複迴圈）"
    if re.search(r"(\S{1,4}?)(?:[\s，,、。]*\1){9,}", text):
        return "同一個字或詞連續重複 10 次以上"
    return None


def _clean(text: str) -> str:
    text = re.sub(r"(?<=[一-鿿])\s+(?=[一-鿿])", "", text)   # 「最 后 那 个」→「最后那个」
    return re.sub(r"\s+", " ", text).strip()


class Transcriber:
    def __init__(self, model_dir, log=print):
        self.log = log
        self.model = MossAudioModel.from_pretrained(
            model_dir,
            dtype=torch.bfloat16,
            device_map="cuda:0",          # 權重直接進 GPU，不先佔滿系統記憶體
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
        ).eval()
        self.model.lm_head = _LastTokenLMHead(self.model.lm_head)
        # 音訊編碼器預設一次處理 64 塊（每塊 4 秒），峰值約 750 MB；改成 8 塊一批，結果相同
        self.model.audio_encoder.conv_chunksize = 8
        self.processor = MossAudioProcessor.from_pretrained(model_dir)
        eos = self.model.generation_config.eos_token_id
        self._pad_id = eos[0] if isinstance(eos, list) else eos   # 單段輸入用不到 padding，只是避免警告

    def close(self):
        """卸載模型、釋放顯存。"""
        del self.model, self.processor
        gc.collect()
        torch.cuda.empty_cache()

    @torch.inference_mode()
    def _generate(self, audio: np.ndarray, repetition_penalty: float) -> tuple[str, bool]:
        limit = max_new_tokens(len(audio) / SAMPLE_RATE)   # 依片段長度推算，超過就當成卡住
        inputs = self.processor(PROMPT, audio).to(self.model.device)
        inputs["audio_data"] = inputs["audio_data"].to(self.model.dtype)
        inputs["audio_input_mask"] = inputs["input_ids"] == self.processor.audio_token_id
        out = self.model.generate(
            **inputs,
            max_new_tokens=limit,
            do_sample=False,
            num_beams=1,
            repetition_penalty=repetition_penalty,
            use_cache=True,
            pad_token_id=self._pad_id,
        )
        new_tokens = out[0, inputs["input_ids"].shape[1]:]
        text = self.processor.decode(new_tokens).strip()
        hit_limit = len(new_tokens) >= limit
        del inputs, out
        torch.cuda.empty_cache()
        return text, hit_limit

    def transcribe(self, audio: np.ndarray, start: float, depth: int = 0) -> list[str]:
        """轉錄一個片段，回傳「[開始–結束] 內容」的行。
        壞掉時：先用防重複設定重跑同一段；還是壞，才從中間最安靜處切兩半各自重跑（最多切兩層）。"""
        end = start + len(audio) / SAMPLE_RATE
        where = f"{fmt_time(start)}–{fmt_time(end)}"
        text, hit_limit = self._generate(audio, REPETITION_PENALTY)
        why = failure_reason(text, hit_limit)
        if why:
            self.log(f"  ⚠ {where} {why}，改用防重複設定重跑")
            text, hit_limit = self._generate(audio, RETRY_REPETITION_PENALTY)
            why = failure_reason(text, hit_limit)
        if why and depth < MAX_SPLIT_DEPTH and end - start > 30:
            self.log(f"  ⚠ {where} 仍然{why}，切成兩半重跑")
            cut = quietest_split(audio)
            return (self.transcribe(audio[:cut], start, depth + 1)
                    + self.transcribe(audio[cut:], start + cut / SAMPLE_RATE, depth + 1))
        if why:
            self.log(f"  ⚠ {where} 重跑仍失敗（{why}），保留結果，請人工檢查")
        return [f"[{where}] {_clean(text)}"]
