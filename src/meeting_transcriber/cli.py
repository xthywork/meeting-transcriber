"""mtr：把長會議錄音轉成給語言模型讀的逐字稿。"""
import argparse
import math
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")   # 減少顯存碎片

from .config import add_arguments, load_settings
from .memory import default_segment_seconds


def log(msg: str):
    print(msg, file=sys.stderr, flush=True)


def plan_segment_length(cfg, mem, budget_gib: float) -> tuple[float, float]:
    """決定每段長度與可前後移動的秒數，確保最長的片段放得進顯存。"""
    limit = mem.max_seconds(budget_gib)
    why = "受模型長度上限限制" if limit >= mem.context_seconds else f"受 {budget_gib:.1f} GiB 顯存限制"
    if limit < 60:
        sys.exit(f"顯存不足：{budget_gib:.1f} GiB 扣掉模型 {mem.weights_gib:.1f} GiB 後，"
                 f"一段只能放 {limit:.0f} 秒，至少要 60 秒")
    tolerance = cfg.segment_tolerance
    if cfg.segment_seconds is None:
        seconds = math.floor(min(default_segment_seconds(mem, limit), limit - tolerance) / 10) * 10
        if seconds < 2 * tolerance:                         # 顯存很小時，移動範圍跟著縮小
            tolerance = math.floor(limit / 3)
            seconds = math.floor(limit - tolerance)
        log(f"依顯存推算：每段 {seconds:g}±{tolerance:g} 秒（最長可放 {limit:.0f} 秒，{why}）")
        return seconds, tolerance
    seconds = cfg.segment_seconds
    if tolerance >= seconds:
        sys.exit(f"切點移動範圍 {tolerance:g} 秒必須小於每段長度 {seconds:g} 秒")
    if seconds + tolerance > limit:
        shorter = math.floor(limit - tolerance)
        log(f"⚠ 每段最長 {seconds + tolerance:g} 秒，超過最長可放的 {limit:.0f} 秒（{why}），"
            f"改成每段 {shorter}±{tolerance:g} 秒")
        seconds = shorter
    return seconds, tolerance


def main():
    ap = argparse.ArgumentParser(
        prog="mtr",
        description="用 MOSS-Audio 把會議錄音轉成逐字稿（每段一行，開頭標時間範圍）。",
    )
    ap.add_argument("audio", type=Path, help="錄音檔（ffmpeg 能讀的格式都可以）")
    ap.add_argument("-o", "--output", type=Path,
                    help="逐字稿存檔位置（預設：錄音檔旁邊的 <檔名>_transcript.md）")
    add_arguments(ap)
    args = ap.parse_args()
    cfg = load_settings(args)

    if not args.audio.is_file():
        sys.exit(f"找不到錄音檔：{args.audio}")
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            sys.exit(f"需要先安裝 {tool}")
    output = args.output or args.audio.with_name(f"{args.audio.stem}_transcript.md")

    import torch
    if not torch.cuda.is_available():
        sys.exit("需要 NVIDIA 顯卡（CUDA）")

    from .audio import duration, find_silences, fmt_time, plan_cuts, read_segment
    from .memory import GIB, RESERVED_GIB, MemoryModel
    from .transcriber import Transcriber
    from .weights import ensure_weights

    model_dir = ensure_weights(cfg.weights_dir, log)
    mem = MemoryModel.from_model_dir(model_dir)
    total_vram = torch.cuda.get_device_properties(0).total_memory / GIB
    budget = min(cfg.max_vram_gb or total_vram, total_vram)
    if budget < total_vram:
        torch.cuda.set_per_process_memory_fraction(budget / total_vram)
    seconds, tolerance = plan_segment_length(cfg, mem, budget)
    longest = seconds + tolerance
    log(f"顯存：可用 {budget:.1f} / {total_vram:.1f} GiB，預估峰值 {mem.peak_gib(longest):.1f} GiB")
    free = torch.cuda.mem_get_info()[0] / GIB
    if free < mem.peak_gib(longest) + RESERVED_GIB / 2:
        log(f"⚠ 顯卡目前只剩 {free:.1f} GiB（其他程式在用），可能會顯存不足")

    t0 = time.time()
    total = duration(args.audio)
    threshold, silences = find_silences(args.audio, cfg.min_silence)
    cuts = plan_cuts(total, silences, seconds - tolerance, longest, warn=log)
    log(f"錄音 {fmt_time(total)}，靜音門檻 {threshold:.1f} dB，找到 {len(silences)} 個停頓，切成 {len(cuts) - 1} 段")

    log("載入模型 ...")
    try:
        transcriber = Transcriber(model_dir, log=log)
    except torch.cuda.OutOfMemoryError:
        sys.exit("顯存不足，放不下模型：請調高 --max-vram 或關掉其他用顯卡的程式")
    try:
        lines = []
        for i, (start, end) in enumerate(zip(cuts, cuts[1:]), 1):
            log(f"[{i}/{len(cuts) - 1}] {fmt_time(start)}–{fmt_time(end)}")
            lines += transcriber.transcribe(read_segment(args.audio, start, end), start)
        peak = torch.cuda.max_memory_allocated() / GIB
    except torch.cuda.OutOfMemoryError:
        sys.exit(f"顯存不足：請用 --segment-seconds 調短每段（目前 {seconds:g} 秒）或調高 --max-vram")
    finally:
        transcriber.close()

    output.write_text("\n\n".join(lines) + "\n", encoding="utf-8")
    log(f"完成：{output}（{(time.time() - t0) / 60:.1f} 分鐘，顯存峰值 {peak:.1f} GiB，模型已卸載）")


if __name__ == "__main__":
    main()
