"""mtr：在本機將多人會議錄音轉為標註說話人的逐字稿。"""
import argparse
import os
import shutil
import subprocess
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")   # 減少顯示記憶體碎片
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
warnings.filterwarnings("ignore")      # 相依套件的棄用提醒，與使用者無關

from . import __version__
from .config import AUTO_MIN_BATCH, MODES, TOLERANCE, VERIFIED_MINUTES, VRAM_SHARE, add_arguments, load_settings

SHORT_HELP = f"""用法：mtr [選項] 錄音檔

  -m 模式      每段長度：{' / '.join(f'{k}（{v} 分）' for k, v in MODES.items())}，或分鐘數；未指定時依顯示記憶體自動選擇
  -v GB        顯示記憶體用量上限；未指定時以總量的 {VRAM_SHARE:.0%} 估算
  -p 段數      同時轉錄的段數；未指定時依顯示記憶體估算
  -o 檔案      逐字稿存檔位置（預設 <檔名>_transcript.md）
  -h           顯示簡短說明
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


class _Formatter(argparse.RawDescriptionHelpFormatter):
    def add_usage(self, usage, actions, groups, prefix=None):
        super().add_usage(usage, actions, groups, prefix="用法：")


_ERRORS = {
    "the following arguments are required: 錄音檔": "缺少錄音檔",
    "unrecognized arguments: ": "無法識別的參數：",
    "argument ": "選項 ",
    "expected one argument": "需要提供一個值",
    "ambiguous option: ": "選項不明確：",
    " could match ": " 可能是 ",
}


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        for en, zh in _ERRORS.items():
            message = message.replace(en, zh)
        message = message.replace(": ", "：")
        self.exit(2, f"mtr：{message}\n請執行 mtr -h 查看用法\n")

    def format_help(self):
        return super().format_help().replace("參數:\n", "參數：\n").replace("選項:\n", "選項：\n")


def build_parser() -> argparse.ArgumentParser:
    ap = _Parser(
        allow_abbrev=False, prog="mtr", usage="mtr [選項] 錄音檔", add_help=False, formatter_class=_Formatter,
        description="使用 MOSS-Transcribe-Diarize 將會議錄音轉為逐字稿，並標註整場一致的說話人（P01、P02…）。\n"
                    "每次換人一行：[分:秒] P01：內容（超過一小時為 [時:分:秒]）。",
        epilog=f"""每段長度與速度（以 RTX 3060 12 GB、2 小時會議為例）：
  段越短，可同時轉錄的段數越多、速度越快；但每段內各人的語音較少，
  跨段對應說話人時較容易將同一人分成多個編號。
  high 15 分約 11 分鐘、mid 10 分約 8~10 分鐘、low 5 分約 5 分鐘、fast 3 分約 4 分鐘。
  超過 {VERIFIED_MINUTES} 分鐘的段長未經驗證，可能遺漏後段內容。

顯示記憶體估算（詳見 README）：
  同時轉錄段數 =（可用量 − 保留 0.6 GB − 權重 1.69 GB）÷ 每段用量，無條件捨去
  可用量：指定 -v 時為 -v；未指定時為顯示卡總量 × {VRAM_SHARE:.0%}。
  每段用量以最長一段（段長 + {TOLERANCE} 秒）估算。
  未指定 -m 時，從 high 依序往下，選擇第一個可同時轉錄至少 {AUTO_MIN_BATCH} 段的段長。
  指定 -p 時即同時轉錄該段數，容納不下時會顯示錯誤；未指定 -m 時改選可容納 -p 段的最長段長。

設定優先順序：指令參數 > 環境變數 > 目前資料夾的 .env > 專案資料夾的 .env > 預設值。

範例：
  mtr 會議.m4a
  mtr -m fast 會議.m4a
  mtr -m 7 -v 10 會議.m4a -o 逐字稿.md
  mtr -m low -p 4 會議.m4a""")
    ap._positionals.title = "參數"
    ap._optionals.title = "選項"
    ap.add_argument("audio", type=Path, metavar="錄音檔", help="錄音檔（支援 ffmpeg 可讀取的格式）")
    ap.add_argument("-o", "--output", type=Path, metavar="檔案",
                    help="逐字稿存檔位置（預設：錄音檔所在資料夾的 <檔名>_transcript.md）")
    add_arguments(ap)
    ap.add_argument("-h", action=_ShortHelp)
    ap.add_argument("-help", "--help", action="help", help="顯示詳細說明")
    ap.add_argument("-V", "--version", action="version", version=f"mtr {__version__}", help="顯示版本")
    return ap


def format_transcript(utterances, names) -> str:
    """每次換人一行：[分:秒] P01：內容。同一人連續的話合併為一行。"""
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
    """回傳 (每段秒數, 同時轉錄段數, 說明)。"""
    from .memory import OUTPUT_TOKENS_PER_SECOND
    if cfg.minutes is None:
        need = cfg.parallel or AUTO_MIN_BATCH
        for name, minutes in MODES.items():
            batch = mem.batch_size(minutes * 60 + TOLERANCE, budget)
            if batch >= need:
                return minutes * 60, cfg.parallel or batch, f"依顯示記憶體自動選擇 {name}"
        minutes = min(MODES.values())
        name = next(k for k, v in MODES.items() if v == minutes)
        batch = mem.batch_size(minutes * 60 + TOLERANCE, budget)
        if cfg.parallel:
            sys.exit(f"顯示記憶體不足：{budget:.1f} GB 在每段 {minutes} 分鐘時最多同時轉錄 {batch} 段，"
                     f"無法同時轉錄 {cfg.parallel} 段；請減少 -p、調高 -v，或以 -m 指定 1~2 分鐘")
        if batch == 0:
            sys.exit(f"顯示記憶體不足：{budget:.1f} GB 最長只能容納 {mem.max_seconds(budget) / 60:.1f} 分鐘的一段，"
                     "請以 -m 指定更短的分鐘數")
        return minutes * 60, batch, f"顯示記憶體較少，選擇最短的 {name}"

    seconds = cfg.minutes * 60
    longest = seconds + TOLERANCE
    if mem.total_tokens(longest) > mem.context_tokens:
        max_minutes = mem.context_tokens / (mem.input_tokens_per_second + OUTPUT_TOKENS_PER_SECOND) / 60
        sys.exit(f"每段 {cfg.minutes:g} 分鐘超過模型單次可處理的長度（約 {max_minutes:.0f} 分鐘）")
    batch = mem.batch_size(longest, budget)
    if batch == 0:
        sys.exit(f"顯示記憶體不足：{budget:.1f} GB 最長只能容納 {mem.max_seconds(budget) / 60:.1f} 分鐘的一段，"
                 "請以 -m 指定更短的分鐘數或調高 -v")
    if cfg.parallel and cfg.parallel > batch:
        sys.exit(f"顯示記憶體不足：{budget:.1f} GB 在每段 {cfg.minutes:g} 分鐘時最多同時轉錄 {batch} 段，"
                 f"無法同時轉錄 {cfg.parallel} 段；請減少 -p、調高 -v，或以 -m 選擇較短的段長")
    if cfg.minutes > VERIFIED_MINUTES:
        log(f"⚠ 每段 {cfg.minutes:g} 分鐘超過已驗證的 {VERIFIED_MINUTES} 分鐘，可能遺漏後段內容")
    name = next((k for k, v in MODES.items() if v == cfg.minutes), None)
    return seconds, cfg.parallel or batch, (f"指定 {name}" if name else "指定分鐘數")


def main():
    if len(sys.argv) == 1:
        print(SHORT_HELP, end="")
        sys.exit(2)
    try:
        _run(build_parser().parse_args())
    except KeyboardInterrupt:
        log("\n已中斷")
        sys.exit(130)


def _run(args):
    cfg = load_settings(args)

    if not args.audio.is_file():
        sys.exit(f"找不到錄音檔：{args.audio}")
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            sys.exit(f"找不到 {tool}，請先安裝 ffmpeg")
    output = args.output or args.audio.with_name(f"{args.audio.stem}_transcript.md")
    if output.is_dir():
        sys.exit(f"輸出位置是資料夾，請指定檔名：{output}")
    if not output.parent.is_dir():
        sys.exit(f"輸出資料夾不存在：{output.parent}")
    if not os.access(output.parent, os.W_OK):
        sys.exit(f"無法寫入輸出資料夾：{output.parent}")

    from .audio import duration, find_silences, fmt_time, plan_cuts, quietest_point, read_segment
    try:
        total = duration(args.audio)
    except (OSError, ValueError, RuntimeError):
        sys.exit(f"無法讀取錄音檔：{args.audio}")

    import torch
    if not torch.cuda.is_available():
        sys.exit("需要 NVIDIA 顯示卡（CUDA）")

    from .memory import GIB, MemoryModel
    from .weights import ensure_weights

    asr_dir, speaker_dir = ensure_weights(cfg.weights_dir, log)
    mem = MemoryModel.from_model_dir(asr_dir)
    total_vram = torch.cuda.get_device_properties(0).total_memory / GIB
    if cfg.max_vram_gb is None:
        budget = total_vram * VRAM_SHARE
        vram_note = f"可用 {budget:.1f} GB（總量 {total_vram:.1f} GB × {VRAM_SHARE:.0%}）"
    else:
        budget = min(cfg.max_vram_gb, total_vram)
        if cfg.max_vram_gb > total_vram:
            log(f"⚠ -v {cfg.max_vram_gb:g} 超過顯示卡總量 {total_vram:.1f} GB，改以總量為上限")
        torch.cuda.set_per_process_memory_fraction(budget / total_vram)
        vram_note = f"上限 {budget:.1f} GB"
    seconds, batch, why = choose_segment(cfg, mem, budget)
    longest = seconds + TOLERANCE
    log(f"{why}：每段 {seconds / 60:g} 分鐘（±{TOLERANCE} 秒），同時轉錄 {batch} 段；"
        f"顯示記憶體{vram_note}，預估峰值 {mem.peak_gib(longest, batch):.1f} GB")
    free = torch.cuda.mem_get_info()[0] / GIB
    if free < mem.peak_gib(longest, batch):
        log(f"⚠ 顯示卡目前僅剩 {free:.1f} GB 可用，不足時會自動減少同時轉錄的段數")

    t0 = time.time()
    try:
        threshold, silences = find_silences(args.audio, cfg.min_silence)
        cuts = plan_cuts(total, silences, seconds - TOLERANCE, longest,
                         quietest=lambda a, b: quietest_point(args.audio, a, b), warn=log)
    except (RuntimeError, subprocess.CalledProcessError):
        sys.exit(f"無法解碼錄音檔：{args.audio}")
    log(f"錄音 {fmt_time(total)}，靜音門檻 {threshold:.1f} dB，找到 {len(silences)} 個停頓，切成 {len(cuts) - 1} 段")

    from .transcriber import Transcriber
    log("載入轉錄模型…")
    try:
        transcriber = Transcriber(asr_dir, mem, log=log)
    except torch.cuda.OutOfMemoryError:
        sys.exit("顯示記憶體不足，無法載入模型：請調高 -v 或關閉其他使用顯示卡的程式")
    try:
        utterances = transcriber.transcribe(lambda s, e: read_segment(args.audio, s, e),
                                            list(zip(cuts, cuts[1:])), batch)
        peak = torch.cuda.max_memory_allocated() / GIB
    except torch.cuda.OutOfMemoryError:
        sys.exit("顯示記憶體不足：請關閉其他使用顯示卡的程式、調高 -v，或以 -m 選擇較短的段長")
    except subprocess.CalledProcessError:
        sys.exit(f"轉錄時無法讀取錄音檔：{args.audio}")
    finally:
        transcriber.close()
    if not utterances:
        log("⚠ 沒有辨識到任何語音")
    log(f"轉錄完成（{(time.time() - t0) / 60:.1f} 分鐘），對應各段說話人…")

    from .speakers import assign_speakers
    try:
        names = assign_speakers(utterances, read_segment(args.audio, 0, total), speaker_dir)
        speakers = f"{len(set(names.values()))} 位說話人"
    except Exception as e:     # 說話人對應失敗時仍保留逐字稿
        log(f"⚠ 跨段說話人對應失敗（{type(e).__name__}），改以「段內編號@該段起始時間」標示說話人")
        starts = {}
        for u in utterances:
            starts.setdefault(u.segment, u.start)
        names = {(u.segment, u.speaker): f"{u.speaker}@{fmt_time(starts[u.segment])}" for u in utterances}
        speakers = "未完成跨段說話人對應"
    output.write_text(format_transcript(utterances, names), encoding="utf-8")
    log(f"完成：{output}（共 {(time.time() - t0) / 60:.1f} 分鐘，{speakers}，顯示記憶體峰值 {peak:.1f} GB）")


if __name__ == "__main__":
    main()
