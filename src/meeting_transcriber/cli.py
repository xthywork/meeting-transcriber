"""mtr：把多人會議錄音轉成標好說話人的逐字稿，給語言模型讀。"""
import argparse
import os
import shutil
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")   # 減少顯存碎片
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
warnings.filterwarnings("ignore")      # 套件內部的棄用提醒，與使用者無關

from . import __version__
from .config import AUTO_MIN_BATCH, MODES, TOLERANCE, VERIFIED_MINUTES, VRAM_SHARE, add_arguments, load_settings

SHORT_HELP = f"""用法：mtr [選項] 錄音檔

  -m 模式      每段長度：{' / '.join(f'{k}（{v} 分）' for k, v in MODES.items())}，或分鐘數；不指定依顯存自動選
  -v GB        顯存用量上限；不指定以總顯存 {VRAM_SHARE:.0%} 推算
  -p 段數      一次並行幾段；不指定依顯存推算
  -o 檔案      逐字稿存檔位置（預設 <檔名>_transcript.md）
  -h           顯示這份簡短說明
  -help        顯示詳細說明
  -V           顯示版本
"""


def log(msg: str):
    print(msg, file=sys.stderr, flush=True)


class _ShortHelp(argparse.Action):
    def __init__(self, option_strings, dest, **kwargs):
        super().__init__(option_strings, dest, nargs=0, default=argparse.SUPPRESS, help="顯示簡短說明")

    def __call__(self, parser, namespace, values, option_string=None):
        print(SHORT_HELP, end="")
        parser.exit()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="mtr", add_help=False, formatter_class=argparse.RawDescriptionHelpFormatter,
        description="用 MOSS-Transcribe-Diarize 把會議錄音轉成逐字稿，並標出整場一致的說話人（P01、P02…）。\n"
                    "每次換人一行：[時:分:秒] P01：內容。跑完會卸載模型、釋放顯存。",
        epilog=f"""每段長度與速度（RTX 3060 12 GB、2 小時會議實測）：
  段越短，一次能並行的段數越多、越快；但每段裡每個人講的話變少，
  跨段對應說話人時比較容易把同一個人拆成好幾個編號（不會把不同人併成同一人）。
  high 15 分約 11 分鐘、mid 10 分約 8 分鐘、low 5 分約 5 分鐘、fast 3 分約 4 分鐘。
  超過 {VERIFIED_MINUTES} 分鐘的段落沒有實測過，模型可能提早結束、漏掉後段。

顯存推算（詳見 README）：
  一次跑幾段 = (可用顯存 − 保留 0.6 GiB − 權重 1.69 GiB) ÷ 每段用量（無條件捨去）
  可用顯存：有 -v 就用 -v（且跑的時候不會超過）；沒有就用顯卡總顯存 × {VRAM_SHARE:.0%}。
  每段用量以最長片段（段長 + {TOLERANCE} 秒）算：KV cache + 預填暫存。
  沒有 -m 時，從 high 往下選第一個一次能並行至少 {AUTO_MIN_BATCH} 段的。
  有 -p 時就一次跑這麼多段：放不下就報錯並告訴你最多幾段；沒有 -m 時改選放得下 -p 段的最長段長。

設定優先順序：指令參數 > 環境變數 > 目前資料夾的 .env > 專案資料夾的 .env > 預設值。

範例：
  mtr 會議.m4a
  mtr -m fast 會議.m4a
  mtr -m 7 -v 10 會議.m4a -o 逐字稿.md
  mtr -m low -p 4 會議.m4a""")
    ap.add_argument("audio", type=Path, help="錄音檔（ffmpeg 能讀的格式都可以）")
    ap.add_argument("-o", "--output", type=Path, metavar="檔案",
                    help="逐字稿存檔位置（預設：錄音檔旁邊的 <檔名>_transcript.md）")
    add_arguments(ap)
    ap.add_argument("-h", action=_ShortHelp)
    ap.add_argument("-help", "--help", action="help", help="顯示詳細說明")
    ap.add_argument("-V", "--version", action="version", version=f"mtr {__version__}", help="顯示版本")
    return ap


def format_transcript(utterances, names) -> str:
    """每次換人一行：[時:分:秒] P01：內容。同一人連續講的話併成一行。"""
    from .audio import fmt_time
    lines, last = [], None
    for u in utterances:
        who = names[(u.segment, u.speaker)]
        if who == last:
            lines[-1] += u.text
        else:
            lines.append(f"[{fmt_time(u.start)}] {who}：{u.text}")
            last = who
    return "\n".join(lines) + "\n"


def choose_segment(cfg, mem, budget: float) -> tuple[float, int, str]:
    """回傳 (每段秒數, 一次並行幾段, 說明)。"""
    from .memory import OUTPUT_TOKENS_PER_SECOND
    too_many = (f"可調高 -v（目前以 {budget:.1f} GiB 推算）、減少 -p，或用 -m 選更短的段落")
    if cfg.minutes is None:
        need = cfg.parallel or AUTO_MIN_BATCH
        for name, minutes in MODES.items():
            batch = mem.batch_size(minutes * 60 + TOLERANCE, budget)
            if batch >= need:
                return minutes * 60, cfg.parallel or batch, f"依顯存自動選 {name}"
        minutes = min(MODES.values())
        name = next(k for k, v in MODES.items() if v == minutes)
        batch = mem.batch_size(minutes * 60 + TOLERANCE, budget)
        if cfg.parallel:
            sys.exit(f"顯存不足：{budget:.1f} GiB 連每段 {minutes} 分鐘都只能一次跑 {batch} 段，放不下 -p {cfg.parallel}；{too_many}")
        if batch == 0:
            sys.exit(f"顯存不足：{budget:.1f} GiB 連一段 {minutes} 分鐘都放不下（最長可放 {mem.max_seconds(budget) / 60:.1f} 分鐘，"
                     "可用 -m 指定更短的分鐘數）")
        return minutes * 60, batch, f"顯存較少，一次不到 {AUTO_MIN_BATCH} 段，選最短的 {name}"

    seconds = cfg.minutes * 60
    longest = seconds + TOLERANCE
    if mem.total_tokens(longest) > mem.context_tokens:
        sys.exit(f"每段 {cfg.minutes:g} 分鐘超過模型一次能處理的長度（{mem.context_tokens} token，"
                 f"約 {mem.context_tokens / (mem.input_tokens_per_second + OUTPUT_TOKENS_PER_SECOND) / 60:.0f} 分鐘）")
    batch = mem.batch_size(longest, budget)
    if batch == 0:
        sys.exit(f"顯存不足：{budget:.1f} GiB 放不下一段 {cfg.minutes:g} 分鐘（最長可放 {mem.max_seconds(budget) / 60:.1f} 分鐘）")
    if cfg.parallel and cfg.parallel > batch:
        sys.exit(f"顯存不足：每段 {cfg.minutes:g} 分鐘時，{budget:.1f} GiB 最多一次跑 {batch} 段，放不下 -p {cfg.parallel}；{too_many}")
    if cfg.minutes > VERIFIED_MINUTES:
        log(f"⚠ 每段 {cfg.minutes:g} 分鐘超過實測過的 {VERIFIED_MINUTES} 分鐘，模型可能提早結束、漏掉後段")
    name = next((k for k, v in MODES.items() if v == cfg.minutes), None)
    return seconds, cfg.parallel or batch, (f"指定 {name}" if name else "指定分鐘數")


def main():
    args = build_parser().parse_args()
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

    from .audio import duration, find_silences, fmt_time, plan_cuts, quietest_point, read_segment
    from .memory import GIB, MemoryModel
    from .weights import ensure_weights

    asr_dir, speaker_dir = ensure_weights(cfg.weights_dir, log)
    mem = MemoryModel.from_model_dir(asr_dir)
    total_vram = torch.cuda.get_device_properties(0).total_memory / GIB
    if cfg.max_vram_gb is None:
        budget = total_vram * VRAM_SHARE
        vram_note = f"總顯存 {total_vram:.1f} GiB × {VRAM_SHARE:.0%} = {budget:.1f} GiB"
    else:
        budget = min(cfg.max_vram_gb, total_vram)
        if cfg.max_vram_gb > total_vram:
            log(f"⚠ -v {cfg.max_vram_gb:g} 超過顯卡總顯存 {total_vram:.1f} GiB，以總顯存為上限")
        torch.cuda.set_per_process_memory_fraction(budget / total_vram)
        vram_note = f"上限 {budget:.1f} GiB（不會超過）"
    seconds, batch, why = choose_segment(cfg, mem, budget)
    longest = seconds + TOLERANCE
    log(f"{why}：每段 {seconds / 60:g} 分鐘（±{TOLERANCE} 秒），一次 {batch} 段；"
        f"顯存 {vram_note}，預估峰值 {mem.peak_gib(longest, batch):.1f} GiB")
    free = torch.cuda.mem_get_info()[0] / GIB
    if free < mem.peak_gib(longest, batch):
        log(f"⚠ 顯卡目前只剩 {free:.1f} GiB（其他程式在用），顯存不足時會自動改成一次跑較少段")

    t0 = time.time()
    total = duration(args.audio)
    threshold, silences = find_silences(args.audio, cfg.min_silence)
    cuts = plan_cuts(total, silences, seconds - TOLERANCE, longest,
                     quietest=lambda a, b: quietest_point(args.audio, a, b), warn=log)
    log(f"錄音 {fmt_time(total)}，靜音門檻 {threshold:.1f} dB，找到 {len(silences)} 個停頓，切成 {len(cuts) - 1} 段")

    from .transcriber import Transcriber
    log("載入轉錄模型 ...")
    try:
        transcriber = Transcriber(asr_dir, mem, log=log)
    except torch.cuda.OutOfMemoryError:
        sys.exit("顯存不足，放不下模型：請調高 -v 或關掉其他用顯卡的程式")
    try:
        utterances = transcriber.transcribe(lambda s, e: read_segment(args.audio, s, e),
                                            list(zip(cuts, cuts[1:])), batch)
        peak = torch.cuda.max_memory_allocated() / GIB
    except torch.cuda.OutOfMemoryError:
        sys.exit("顯存不足：請關掉其他用顯卡的程式、調高 -v，或用 -m 選更短的段落")
    finally:
        transcriber.close()
    log(f"轉錄完成（{(time.time() - t0) / 60:.1f} 分鐘，模型已卸載），對應各段說話人 ...")

    from .speakers import assign_speakers
    names = assign_speakers(utterances, read_segment(args.audio, 0, total), speaker_dir)
    output.write_text(format_transcript(utterances, names), encoding="utf-8")
    log(f"完成：{output}（共 {(time.time() - t0) / 60:.1f} 分鐘，{len(set(names.values()))} 位說話人，"
        f"顯存峰值 {peak:.1f} GiB）")


if __name__ == "__main__":
    main()
