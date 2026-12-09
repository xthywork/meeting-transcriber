"""用 ffmpeg 讀音訊、找停頓、決定切點。"""
import json
import subprocess
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000           # 模型要求 16 kHz 單聲道
FRAME = SAMPLE_RATE // 10     # 每 0.1 秒計算一次音量
QUIET_PERCENTILE = 10         # 以錄音中最安靜的 10% 作為背景聲
QUIET_MARGIN_DB = 2           # 音量在背景聲 + 2 dB 以內視為安靜


def duration(src: Path) -> float:
    """錄音長度（秒）；無法讀取時拋出 RuntimeError。"""
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(src)],
        capture_output=True, text=True,
    )
    try:
        return float(json.loads(proc.stdout)["format"]["duration"])
    except (KeyError, ValueError) as e:
        raise RuntimeError(f"無法讀取錄音長度：{src}") from e


def frame_levels(src: Path) -> np.ndarray:
    """整份錄音每 0.1 秒的音量（dB）。邊解碼邊計算，不需將整份音訊載入記憶體。"""
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", str(src), "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"],
        stdout=subprocess.PIPE,
    )
    levels, chunk = [], FRAME * 4 * 600            # 一次讀 60 秒
    while raw := proc.stdout.read(chunk):
        x = np.frombuffer(raw[: len(raw) // (FRAME * 4) * FRAME * 4], dtype=np.float32).astype(np.float64)
        levels.append(10 * np.log10((x.reshape(-1, FRAME) ** 2).mean(1) + 1e-12))
    if proc.wait():
        raise RuntimeError(f"ffmpeg 無法解碼：{src}")
    return np.concatenate(levels) if levels else np.zeros(0)


def find_silences(src: Path, min_silence: float) -> tuple[float, list[tuple[float, float]]]:
    """找出所有長度至少 min_silence 秒的停頓，回傳 (門檻 dB, [(開始秒, 結束秒), ...])。
    門檻為「最安靜 10% 的音量 + 2 dB」，依每份錄音本身的背景聲決定。"""
    db = frame_levels(src)
    if not len(db):
        return 0.0, []
    threshold = float(np.percentile(db, QUIET_PERCENTILE)) + QUIET_MARGIN_DB
    quiet = np.concatenate([[False], db < threshold, [False]])
    edges = np.flatnonzero(np.diff(quiet.astype(np.int8)))
    min_frames = round(min_silence * 10)
    return threshold, [(s / 10, e / 10) for s, e in zip(edges[::2], edges[1::2]) if e - s >= min_frames]


def plan_cuts(total: float, silences, lo: float, hi: float, quietest, warn=print) -> list[float]:
    """從頭開始，每段切在 lo~hi 秒之間最長的停頓；剩餘長度在 hi 秒以內時作為最後一段。
    範圍內沒有停頓時（例如持續有人說話），改切在範圍內音量最低的 0.5 秒（quietest(a, b) 回傳秒數）。
    最後一段盡量保留至少 lo/2 秒，避免過短的結尾段。"""
    cuts = [0.0]
    while total - cuts[-1] > hi:
        start = cuts[-1]
        cands = [(e - s, (s + e) / 2) for s, e in silences if start + lo <= (s + e) / 2 <= start + hi]
        cands = [c for c in cands if total - c[1] >= lo / 2] or cands
        if cands:
            cuts.append(max(cands)[1])
        else:
            cut = quietest(start + lo, max(start + lo, min(start + hi, total - lo / 2)))
            warn(f"  {fmt_time(start)} 之後 {lo:.0f}~{hi:.0f} 秒內沒有停頓，改切在音量最低處 {fmt_time(cut)}")
            cuts.append(cut)
    cuts.append(total)
    return cuts


def quietest_point(src: Path, a: float, b: float) -> float:
    """在 a~b 秒之間找出平均能量最低的 0.5 秒（每 0.1 秒取樣一次），回傳其中點（秒）。"""
    if b - a <= 0.5:
        return (a + b) / 2
    audio = read_segment(src, a, b)
    win, hop = SAMPLE_RATE // 2, SAMPLE_RATE // 10
    if len(audio) <= win:
        return (a + b) / 2
    power = np.concatenate([[0.0], np.cumsum(audio.astype(np.float64) ** 2)])
    starts = np.arange(0, len(audio) - win + 1, hop)
    energy = power[starts + win] - power[starts]
    return a + (starts[int(energy.argmin())] + win / 2) / SAMPLE_RATE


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
