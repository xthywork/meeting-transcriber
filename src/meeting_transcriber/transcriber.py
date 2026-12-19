"""MOSS-Transcribe-Diarize 批次轉錄：同時轉錄多段，失敗的段重新轉錄或切半。"""
import gc
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from transformers import Qwen2Tokenizer, WhisperFeatureExtractor

from . import graphdecode, kvcache, specdecode
from .audio import SAMPLE_RATE, quietest_split
from .memory import MemoryModel
from .moss.modeling import MossTranscribeDiarizeForConditionalGeneration
from .moss.processing import MossTranscribeDiarizeProcessor

# 官方預設提示詞（OpenMOSS inference_utils.DEFAULT_PROMPT）
PROMPT = ("请将音频转写为文本，每一段需以起始时间戳和说话人编号（[S01]、[S02]、[S03]…）开头，"
          "正文为对应的语音内容，并在段末标注结束时间戳，以清晰标明该段语音范围。")
REPETITION_PENALTY = 1.0
RETRY_REPETITION_PENALTY = 1.05
MAX_SPLIT_DEPTH = 2          # 重新轉錄仍失敗時切半，最多兩層（通常約為原段長的 1/4）
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_HEAD = re.compile(r"\[([\d.]*)\]\[(S\d+)\]")                  # 句首：[開始秒數][說話人]；秒數另外檢查
_TAIL = re.compile(r"\[([\d.]*)\]([^\[\]]*)$")                  # 句尾：[結束秒數]，其後可能有標點等殘留
_LEFTOVER = re.compile(r"\[[\d.]*\]|\[S\d+\]")                    # 句中殘留的時間戳或說話人標記（正文的 [方案B] 等保留）
# 同一字/詞（1–4 字，不含標點）在一句之內連續重複 30 次才視為模型卡住。
# 正常的附和、口吃常連續 5–9 次，曾有實際連說 10 次被誤判而整段重新轉錄；
# 真正卡住時通常一路重複到輸出上限，另由 hit_limit 判斷。
REPEAT_LIMIT = 30
_SEP = r"\s，,、。！!？?…；;：:"
_REPEAT = re.compile(rf"([^{_SEP}]{{1,4}}?)(?:[{_SEP}]*\1){{{REPEAT_LIMIT - 1},}}")
_MARKER = re.compile(r"\[[\d.]+\]|\[S\d+\]")      # 時間戳與說話人標記


@dataclass
class Utterance:
    start: float        # 整份錄音中的秒數
    end: float
    segment: int        # 第幾段（說話人編號只在同一段內一致）
    speaker: str        # 段內編號，例如 S01
    text: str


def parse_segment(text: str, seg_len: float) -> tuple[list[tuple[float, float, str, str]], int]:
    """解析一段的模型輸出，回傳 ([(開始秒, 結束秒, 說話人, 內容)], 格式不完整的句數)。
    格式不完整時盡量保留文字，但不讓一處錯誤影響整段：
    - 句中缺少或無法辨識結束時間戳時保留該句，結束時間設為開始時間（不納入聲紋計算）；
    - 最後一句缺少結束時間戳時略過：實測靜音時模型會編出一句沒有結束時間戳的話，真實會議未見過這種情況；
    - 第一個句首之前的文字、句中殘留的錯誤標記不列入內容；
    - 超過該段長度的部分為補齊用的靜音，略過。"""
    heads = list(_HEAD.finditer(text))
    issues = int(bool(text[:heads[0].start()].strip())) if heads else 0
    result, last_end = [], 0.0
    for h, nxt in zip(heads, heads[1:] + [None]):
        speaker = h.group(2)
        if _NUMBER.fullmatch(h.group(1)):
            start = float(h.group(1))
        else:                       # 開始時間無法辨識：以上一句的結束時間代替
            start = last_end
            issues += 1
        body = text[h.end():nxt.start() if nxt else len(text)]
        tail = _TAIL.search(body)
        end = start
        if tail and _NUMBER.fullmatch(tail.group(1)):
            end, body = min(max(float(tail.group(1)), start), seg_len), body[:tail.start()]
            last_end = end
            issues += bool(tail.group(2).strip())
        else:
            issues += 1
            if nxt is None:
                continue
        if _LEFTOVER.search(body):
            body = _LEFTOVER.sub("", body)
            issues += 1
        body = body.strip()
        if body and start < seg_len:
            result.append((start, end, speaker, body))
    return result, issues


def failure_reason(text: str, hit_limit: bool) -> str | None:
    if hit_limit:
        return "輸出用完上限（可能卡住）"
    if text.strip() and not _HEAD.search(text):
        return "輸出格式無法辨識"
    for piece in _MARKER.split(text):       # 逐句檢查，不同句（含不同說話人）的重複不累加
        m = _REPEAT.search(piece)
        if m:
            return f"「{m.group(1)}」連續重複 {REPEAT_LIMIT} 次以上"
    return None


class Transcriber:
    def __init__(self, model_dir: Path, mem: MemoryModel, log=print):
        kvcache.install()
        self.mem, self.log = mem, log
        self.failed: list[str] = []     # 切半後仍失敗、保留現有結果的段
        self.model = MossTranscribeDiarizeForConditionalGeneration.from_pretrained(
            model_dir, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
        proc_cfg = json.loads((model_dir / "processor_config.json").read_text())
        self.processor = MossTranscribeDiarizeProcessor(
            feature_extractor=WhisperFeatureExtractor.from_pretrained(model_dir),
            tokenizer=Qwen2Tokenizer.from_pretrained(model_dir),
            chat_template=(model_dir / "chat_template.jinja").read_text(),
            **{k: proc_cfg[k] for k in ("audio_tokens_per_second", "audio_merge_size",
                                         "time_marker_every_seconds", "enable_time_marker")},
        )
        self.prompt = self.processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": PROMPT}]}],
            tokenize=False, add_generation_prompt=True)
        eos = self.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])
        # 兩種 CUDA Graph 解碼共用相同的模型結構與生成設定檢查。
        self.decode_mode = os.environ.get("MTT_DECODE", "spec")
        if self.decode_mode != "hf":
            reason = graphdecode.unsupported_reason(self.model.config.text_config, self.model.generation_config)
            if reason:
                self.decode_mode = "hf"
                log(f"  ⚠ {reason}，與加速解碼不符，改用一般解碼（較慢）")

    def _generate(self, audios: list[np.ndarray], penalty: float) -> list[tuple[str, bool]]:
        """同時轉錄多段，回傳每段 (原始輸出, 是否用完輸出上限)。
        同批各段以靜音補齊至相同長度，使輸入長度一致、不需 padding。"""
        n = max(len(a) for a in audios)
        padded = [np.pad(a, (0, n - len(a))) for a in audios]
        inputs = self.processor(text=[self.prompt] * len(padded), audio=padded, return_tensors="pt").to("cuda")
        inputs["input_features"] = inputs["input_features"].to(torch.bfloat16)
        limit = self.mem.max_new_tokens(n / SAMPLE_RATE)
        try:
            with torch.inference_mode():
                new = self._decode(inputs, limit, penalty)
        finally:
            kvcache.CAPACITY = 0
        results = []
        for row in new.tolist():
            stop = next((i for i, t in enumerate(row) if t in self.eos), None)
            tokens = row if stop is None else row[:stop]
            results.append((self.processor.tokenizer.decode(tokens, skip_special_tokens=True).strip(), stop is None))
        del inputs, new
        torch.cuda.empty_cache()
        return results

    def _decode(self, inputs, limit: int, penalty: float):
        """推測解碼 → 逐步 CUDA Graph → 一般解碼。失敗的方式之後停用，顯示記憶體不足則由呼叫端縮小批次。"""
        prompt_len = inputs["input_ids"].shape[1]
        while self.decode_mode != "hf":
            # 重新轉錄只跳過這一次推測解碼，不影響下一批。
            spec = self.decode_mode == "spec" and penalty == 1.0
            decoder = specdecode if spec else graphdecode
            kvcache.CAPACITY = prompt_len + limit + (specdecode.KV_EXTRA if spec else 0)
            try:
                return decoder.generate(self.model, inputs, limit, self.eos, penalty)
            except torch.cuda.OutOfMemoryError:
                raise
            except Exception as e:
                detail = (str(e).strip().splitlines() or [""])[0][:200]
                self.decode_mode = "graph" if spec else "hf"
                current, fallback = ("推測解碼", "逐步 CUDA Graph 解碼") if spec else ("逐步 CUDA Graph 解碼", "一般解碼（較慢）")
                self.log(f"  ⚠ {current}發生錯誤（{type(e).__name__}: {detail}），改用{fallback}")
            torch.cuda.empty_cache()    # 離開 except 後，失敗那次的 KV 才會釋放

        kvcache.CAPACITY = prompt_len + limit
        return self.model.generate(**inputs, max_new_tokens=limit, do_sample=False,
                                   repetition_penalty=penalty)[:, prompt_len:]

    def _run_batches(self, jobs: list[dict], batch: int, penalty: float):
        """jobs 依長度由長到短分批；顯示記憶體不足時將該批減半後重試。結果寫入 job["text"]、job["fail"]。"""
        jobs = sorted(jobs, key=lambda j: j["end"] - j["start"], reverse=True)
        i = 0
        while i < len(jobs):
            group = jobs[i:i + batch]
            try:
                outs = self._generate([j["audio"] for j in group], penalty)
            except torch.cuda.OutOfMemoryError:
                if len(group) == 1:
                    raise
                outs = None
            if outs is None:
                torch.cuda.empty_cache()    # 在 except 之外：錯誤物件釋放後，失敗那次的記憶體才會真正釋放
                batch = max(1, len(group) // 2)     # 以實際段數減半，避免剩餘段數較少時重試相同的批次
                self.log(f"  ⚠ 顯示記憶體不足，改為同時轉錄 {batch} 段")
                continue
            for j, (text, hit_limit) in zip(group, outs):
                j["text"], j["fail"] = text, failure_reason(text, hit_limit)
            i += len(group)
            self.done += sum(j["end"] - j["start"] for j in group if not j["fail"])
            self.log(f"  {self.done / self.total:4.0%}  完成 {len(group)} 段"
                     + "".join(f"；⚠ {j['label']} {j['fail']}" for j in group if j["fail"]))
        return batch

    def transcribe(self, read, segments: list[tuple[float, float]], parallel: int) -> list[Utterance]:
        """read(start, end) 讀取音訊；parallel 為同時轉錄的段數（切半後的段沿用同一數值）。
        每一輪：全部以 repetition penalty 1.0 轉錄 → 失敗的以 1.05 重新轉錄 → 仍失敗則切半，進入下一輪。"""
        from .audio import fmt_time
        self.total, self.done = sum(e - s for s, e in segments), 0.0
        jobs = [dict(start=s, end=e, depth=0, label=f"{fmt_time(s)}–{fmt_time(e)}") for s, e in segments]
        finished, batch = [], parallel
        while jobs:
            for j in jobs:
                j["audio"] = read(j["start"], j["end"])
            batch = self._run_batches(jobs, batch, REPETITION_PENALTY)
            retry = [j for j in jobs if j["fail"]]
            if retry:
                self.log(f"  {len(retry)} 段以 repetition penalty {RETRY_REPETITION_PENALTY} 重新轉錄")
                batch = self._run_batches(retry, batch, RETRY_REPETITION_PENALTY)
            next_jobs = []
            for j in jobs:
                if not j["fail"]:
                    finished.append(j)
                elif j["depth"] < MAX_SPLIT_DEPTH:
                    mid = j["start"] + quietest_split(j["audio"]) / SAMPLE_RATE
                    self.log(f"  {j['label']} 重新轉錄仍失敗，在 {fmt_time(mid)} 切半")
                    for s, e in ((j["start"], mid), (mid, j["end"])):
                        next_jobs.append(dict(start=s, end=e, depth=j["depth"] + 1,
                                              label=f"{fmt_time(s)}–{fmt_time(e)}"))
                else:
                    self.log(f"  ⚠ {j['label']} 切半後仍失敗（{j['fail']}），保留現有結果")
                    finished.append(j)
                j.pop("audio")
            jobs = next_jobs

        finished.sort(key=lambda j: j["start"])
        utterances = []
        for n, j in enumerate(finished):
            parsed, issues = parse_segment(j["text"], j["end"] - j["start"])
            if issues:
                self.log(f"  ⚠ {j['label']} 有 {issues} 處輸出格式不完整，已保留可確認的文字（結尾未完成的句子略過）")
            for a, b, spk, text in parsed:
                utterances.append(Utterance(j["start"] + a, j["start"] + b, n, spk, text))
        self.failed = [j["label"] for j in finished if j["fail"]]
        return utterances

    def close(self):
        """卸載模型，釋放顯示記憶體。"""
        del self.model
        gc.collect()
        torch.cuda.empty_cache()
