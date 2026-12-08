# 改寫自 OpenMOSS/MOSS-Audio src/processing_moss_audio.py（Apache-2.0，commit 66326e6）。
# 只保留本工具用到的路徑：單段音訊 + 文字提示詞 → 模型輸入；輸出結果與原版相同。
from dataclasses import dataclass

import numpy as np
import torch
from transformers import AutoTokenizer, BatchEncoding
from transformers.models.whisper.feature_extraction_whisper import WhisperFeatureExtractor


@dataclass
class MelConfig:
    mel_sr: int = 16000
    mel_dim: int = 128
    mel_n_fft: int = 400
    mel_hop_length: int = 160
    mel_dtype: torch.dtype = torch.bfloat16


class MossAudioProcessor:
    audio_token_id = 151654
    audio_start_id = 151669
    audio_end_id = 151670
    # 時間標記：每 2 秒（= 25 個音訊 token，12.5 token/秒）插入秒數的數字 token
    _digit_token_ids = {str(d): 15 + d for d in range(10)}
    audio_tokens_per_second = 12.5
    time_marker_every_seconds = 2

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.config = MelConfig()
        self._fe = WhisperFeatureExtractor(
            feature_size=self.config.mel_dim,
            sampling_rate=self.config.mel_sr,
            hop_length=self.config.mel_hop_length,
            n_fft=self.config.mel_n_fft,
        )

    @classmethod
    def from_pretrained(cls, path):
        return cls(AutoTokenizer.from_pretrained(path, use_fast=False))

    def _extract_mel(self, audio: np.ndarray) -> torch.Tensor:
        wav = np.asarray(audio, dtype=np.float32)[None, ...]
        feats = self._fe._np_extract_fbank_features(wav, device="cpu")
        return torch.from_numpy(feats[0]).to(self.config.mel_dtype)

    @staticmethod
    def _num_audio_tokens(mel_len: int) -> int:
        for _ in range(3):                      # 編碼器有三層 stride 2 的卷積
            mel_len = (mel_len - 1) // 2 + 1
        return mel_len

    def _audio_placeholder_ids(self, n_tokens: int) -> list[int]:
        every = int(self.audio_tokens_per_second * self.time_marker_every_seconds)
        ids: list[int] = []
        used = 0
        for second in range(self.time_marker_every_seconds,
                            int(n_tokens / self.audio_tokens_per_second) + 1,
                            self.time_marker_every_seconds):
            pos = (second // self.time_marker_every_seconds) * every
            if pos > used:
                ids.extend([self.audio_token_id] * (pos - used))
                used = pos
            ids.extend(self._digit_token_ids[d] for d in str(second))
        ids.extend([self.audio_token_id] * (n_tokens - used))
        return ids

    def __call__(self, prompt: str, audio: np.ndarray) -> BatchEncoding:
        mel = self._extract_mel(audio)
        n_tokens = self._num_audio_tokens(mel.shape[-1])
        encode = lambda s: self.tokenizer.encode(s, add_special_tokens=False)
        input_ids = (
            encode("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n")
            + [self.audio_start_id] + self._audio_placeholder_ids(n_tokens) + [self.audio_end_id]
            + encode(f"\n{prompt}<|im_end|>\n<|im_start|>assistant\n")
        )
        input_ids = torch.tensor([input_ids], dtype=torch.long)
        return BatchEncoding(data={
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
            "audio_data": mel[None, ...],
            "audio_data_seqlens": torch.tensor([mel.shape[-1]], dtype=torch.long),
        }, tensor_type="pt")

    def decode(self, token_ids) -> str:
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)
