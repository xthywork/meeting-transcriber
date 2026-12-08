"""用 ffmpeg 讀音訊、找停頓、決定切點。"""
import json
import re
import subprocess
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000          # 模型要求 16 kHz 單聲道


def _ffmpeg_stderr(src: Path, audio_filter: str) -> str:
    return subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", str(src), "-af", audio_filter, "-f", "null", "-"],
        capture_output=True, text=True,
    ).stderr


def duration(src: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(src)],
        check=True, capture_output=True, text=True,
    ).stdout
    return float(json.loads(out)["format"]["duration"])


def find_silences(src: Path, min_silence: float) -> tuple[float, list[tuple[float, float]]]:
    """找出所有至少停 min_silence 秒的停頓，回傳 (門檻 dB, [(開始秒, 結束秒), ...])。
    門檻取「平均音量 − 2 dB」（限制在 -50 ~ -25 dB），讓音量大小不同的錄音都能用。"""
    mean = float(re.search(r"mean_volume: (-?[\d.]+) dB", _ffmpeg_stderr(src, "volumedetect")).group(1))
    threshold = max(-50.0, min(-25.0, mean - 2))
    out = _ffmpeg_stderr(src, f"silencedetect=noise={threshold}dB:d={min_silence}")
    starts = [float(x) for x in re.findall(r"silence_start: (-?[\d.]+)", out)]
    ends = [float(x) for x in re.findall(r"silence_end: (-?[\d.]+)", out)]
    return threshold, list(zip(starts, ends))


def plan_cuts(total: float, silences, lo: float, hi: float, warn=print) -> list[float]:
    """從頭開始，每段在 lo~hi 秒之間挑停頓最久的地方切；剩下不到 hi 秒就整段收尾。
    範圍內沒有停頓時放寬到 lo/2 秒；還是沒有才直接切在 hi 秒。
    盡量讓最後一段至少留 lo/2 秒，避免收尾只剩幾秒的碎片。"""
    cuts = [0.0]
    while total - cuts[-1] > hi:
        start = cuts[-1]
        for a in (lo, lo / 2):
            cands = [(e - s, (s + e) / 2) for s, e in silences if start + a <= (s + e) / 2 <= start + hi]
            cands = [c for c in cands if total - c[1] >= lo / 2] or cands
            if cands:
                cuts.append(max(cands)[1])
                break
        else:
            warn(f"⚠ {fmt_time(start)} 之後 {lo / 2:.0f}~{hi:.0f} 秒內沒有停頓，直接切在 {hi:.0f} 秒")
            cuts.append(start + hi)
    cuts.append(total)
    return cuts


def read_segment(src: Path, start: float, end: float) -> np.ndarray:
    """用 ffmpeg 直接解出一段 16 kHz 單聲道 float32，不寫暫存檔。"""
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", str(start), "-t", str(end - start), "-i", str(src),
         "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"],
        check=True, capture_output=True,
    ).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def quietest_split(audio: np.ndarray) -> int:
    """在中間 ±25% 範圍內找最安靜的 0.5 秒，回傳切點（樣本位置）。"""
    win = SAMPLE_RATE // 2
    lo, hi = len(audio) // 4, len(audio) * 3 // 4
    best, best_energy = len(audio) // 2, float("inf")
    for i in range(lo, hi - win, win // 2):
        energy = float((audio[i:i + win] ** 2).mean())
        if energy < best_energy:
            best, best_energy = i + win // 2, energy
    return best


def fmt_time(sec: float) -> str:
    h, rem = divmod(int(round(sec)), 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"
