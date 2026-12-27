"""mtt：在本機將多人會議錄音轉為標註說話人的逐字稿。"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path
from string import ascii_letters, digits, punctuation

from . import __version__
from .update import FLAGS as UPDATE_FLAGS, update
from .memory import FREE_RESERVED_GIB, OUTPUT_TOKENS_PER_SECOND, RESERVED_GIB
from .config import (HIGH_MIN_GIB, IS_SOURCE_INSTALL, MODES, TOLERANCE, VERIFIED_MINUTES, WEIGHTS_DIR, add_arguments,
                     load_settings)

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")   # 減少顯示記憶體碎片
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
# 下載暫存與顯示卡驅動的編譯快取都放在專案資料夾內，不寫入系統的其他位置
os.environ["HF_HOME"] = str(WEIGHTS_DIR / ".cache" / "huggingface")
os.environ["CUDA_CACHE_PATH"] = str(WEIGHTS_DIR / ".cache" / "nv")
warnings.filterwarnings("ignore")      # 相依套件的棄用提醒，與使用者無關

PLAIN_GAP = 2.0       # plain：兩句間隔達此秒數就另起一段
PLAIN_LENGTH = 200    # plain：段落達此字數後，從下一句換段，不拆句
PLAIN_SPACE_AFTER = ascii_letters + digits + punctuation    # 前一句以可見 ASCII 字元結尾
PLAIN_SPACE_BEFORE = ascii_letters + digits + "([{<'\""    # 後一句以半形英數字、左括號或引號開頭

SHORT_HELP = f"""用法：mtt [選項] 錄音檔 [輸出檔]

  錄音檔       ffmpeg 可讀取的錄音或影片檔
  輸出檔       逐字稿存檔位置，可寫相對路徑（./、../）或絕對路徑（/、~/）；
               未指定時存為 ./<錄音檔名>.md，指定資料夾（例如 ./紀錄/）時存為該資料夾的 <錄音檔名>.md；
               檔案已存在時會先詢問是否覆蓋

  -m 模式      每段長度：{' / '.join(f'{k}（{v} 分）' for k, v in MODES.items())}，或分鐘數；未指定時依顯示記憶體自動選擇
  -r GB        顯示記憶體用量上限；未指定時以顯示卡的剩餘空間估算
  -p 段數      同時轉錄的段數；未指定時依顯示記憶體估算
  -d 方式      解碼方式：spec（預設）/ graph（1.0.0 方式）/ hf（最慢）；通常不需指定
  -f 格式      輸出格式：meeting（預設，時間與說話人）/ text（逐句標時間）/ plain（只留正文，分段）
  -h           顯示簡短說明
  -help        顯示詳細說明
  -v           顯示版本
  --update     更新至最新版

  選項可放在錄音檔與輸出檔的前面、中間或後面。
"""


def log(msg: str):
    print(msg, file=sys.stderr, flush=True)


class _ShortHelp(argparse.Action):
    def __init__(self, option_strings, dest, **kwargs):
        super().__init__(option_strings, dest, nargs=0, default=argparse.SUPPRESS, help="顯示簡短說明")

    def __call__(self, parser, namespace, values, option_string=None):
        print(SHORT_HELP, end="")
        parser.exit()


class _Update(argparse.Action):
    def __init__(self, option_strings, dest, **kwargs):
        super().__init__(option_strings, dest, nargs=0, default=argparse.SUPPRESS, help="更新至最新版")

    def __call__(self, parser, namespace, values, option_string=None):
        parser.exit(update())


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
        self.exit(2, f"mtt：{message}\n請執行 mtt -h 查看用法\n")

    def format_help(self):
        return super().format_help().replace("參數:\n", "參數：\n").replace("選項:\n", "選項：\n")


def build_parser() -> argparse.ArgumentParser:
    ap = _Parser(
        allow_abbrev=False, prog="mtt", usage="mtt [選項] 錄音檔 [輸出檔]", add_help=False, formatter_class=_Formatter,
        description="使用 MOSS-Transcribe-Diarize 將會議錄音轉為逐字稿，預設標註整場一致的說話人（P01、P02…）。\n"
                    "每次換人一行：[分:秒] P01：內容（超過一小時為 [時:分:秒]）。",
        epilog=f"""每段長度與速度（2 小時會議，未指定 -r、-p，顯示卡未被其他程式占用）：
  段越短，可同時轉錄的段數越多、速度越快；但每段內各人的語音較少，
  跨段對應說話人時較容易將同一人分成多個編號。
  RTX 3060 12 GB（0.8.0 加速前）：high 15 分約 11 分鐘、mid 10 分約 8 分鐘、fast 5 分約 5 分鐘。
  RTX 5070 Ti 16 GB：high 15 分約 3.5 分鐘、mid 10 分約 2.6 分鐘、fast 5 分約 1.7 分鐘。
  段長建議不超過 {VERIFIED_MINUTES} 分鐘：更長的段尚未充分驗證，且同時轉錄的段數較少、總時間反而較長；實測 30 分鐘會遺漏結尾。

顯示記憶體估算：
  同時轉錄段數 =（可用量 − 保留 − 權重 1.69 GB）÷ 每段用量，無條件捨去
  可用量與保留：指定 -r 時為 -r 與 0.6 GB；
  未指定時為啟動時顯示卡的剩餘空間與 0.3 GB（CUDA 執行環境已從剩餘空間扣除）。
  每段用量以最長一段（段長 + {TOLERANCE} 秒）估算。
  未指定 -m 時，可用量 {HIGH_MIN_GIB} GB 以上用 high，不足時用 mid，容納不下 mid 時用 fast；段數為可容納的最大值。
  指定 -p 時即同時轉錄該段數，容納不下時會顯示錯誤；未指定 -m 時改選可容納 -p 段的最長段長。

設定優先順序：指令參數 > 環境變數 > 專案資料夾的 .env > 預設值。
選項可放在錄音檔與輸出檔的前面、中間或後面。輸出檔已存在時，會先詢問是否覆蓋。

範例：
  mtt 會議.m4a                     存為 ./會議.md
  mtt 會議.m4a ./紀錄/週會.md      存為 ./紀錄/週會.md
  mtt 會議.m4a ~/紀錄/             存為 ~/紀錄/會議.md
  mtt -f text 訪談.m4a              每句一行，保留時間
  mtt -f plain 演講.m4a             只留正文，合併成段落
  mtt -m fast 會議.m4a
  mtt -m 7 -r 10 會議.m4a ./紀錄/
  mtt -m fast -p 4 會議.m4a ./週會.md""")
    ap._positionals.title = "參數"
    ap._optionals.title = "選項"
    ap.add_argument("audio", type=Path, metavar="錄音檔", help="錄音檔（支援 ffmpeg 可讀取的格式）")
    ap.add_argument("output", nargs="?", metavar="輸出檔",
                    help="逐字稿存檔位置，可寫相對路徑（./、../）或絕對路徑（/、~/）"
                         "（預設：./<錄音檔名>.md；指定資料夾時存到該資料夾的 <錄音檔名>.md）")
    add_arguments(ap)
    ap.add_argument("-h", action=_ShortHelp)
    ap.add_argument("-help", "--help", action="help", help="顯示詳細說明")
    ap.add_argument("-v", "-V", "--version", action="version", version=f"mtt {__version__}", help="顯示版本")
    ap.add_argument("--update", action=_Update)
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


def format_text(utterances) -> str:
    """每句一行，保留開始時間。"""
    from .audio import fmt_time
    return "".join(f"[{fmt_time(u.start)}] {u.text}\n" for u in utterances)


def format_plain(utterances) -> str:
    """依段內換人、停頓與字數分段，段落間空一行。"""
    paragraphs = []
    prev = None
    for u in utterances:
        # 不同轉錄段的說話人編號各自從頭編起，不能跨段比較。
        if (prev is None or (u.segment == prev.segment and u.speaker != prev.speaker)
                or u.start - prev.end >= PLAIN_GAP or len(paragraphs[-1]) >= PLAIN_LENGTH):
            paragraphs.append(u.text)
        else:
            space = " " if prev.text[-1] in PLAIN_SPACE_AFTER and u.text[0] in PLAIN_SPACE_BEFORE else ""
            paragraphs[-1] += space + u.text
        prev = u
    return "\n\n".join(paragraphs) + "\n"


def choose_segment(cfg, mem, budget: float, reserved: float = RESERVED_GIB) -> tuple[float, int, str]:
    """回傳 (每段秒數, 同時轉錄段數, 說明)。"""
    if cfg.minutes is None:
        need = cfg.parallel or 1
        modes = list(MODES.items())
        if budget < HIGH_MIN_GIB:            # 顯示記憶體較少時，以 mid 同時轉錄多段比 high 單段快
            modes = modes[1:]
        for name, minutes in modes:
            batch = mem.batch_size(minutes * 60 + TOLERANCE, budget, reserved)
            if batch >= need:
                return minutes * 60, cfg.parallel or batch, f"依顯示記憶體自動選擇 {name}"
        minutes = min(MODES.values())
        batch = mem.batch_size(minutes * 60 + TOLERANCE, budget, reserved)
        if cfg.parallel and batch:
            sys.exit(f"顯示記憶體不足：{budget:.1f} GB 在每段 {minutes} 分鐘時最多同時轉錄 {batch} 段，"
                     f"無法同時轉錄 {cfg.parallel} 段；請減少 -p、調高 -r，或以 -m 指定更短的分鐘數")
        sys.exit(f"顯示記憶體不足：{budget:.1f} GB 最長只能容納 {mem.max_seconds(budget, reserved) / 60:.1f} 分鐘的一段，"
                 "請以 -m 指定更短的分鐘數")

    seconds = cfg.minutes * 60
    longest = seconds + TOLERANCE
    if mem.total_tokens(longest) > mem.context_tokens:
        max_minutes = mem.context_tokens / (mem.input_tokens_per_second + OUTPUT_TOKENS_PER_SECOND) / 60
        sys.exit(f"每段 {cfg.minutes:g} 分鐘超過模型單次可處理的長度（約 {max_minutes:.0f} 分鐘）")
    batch = mem.batch_size(longest, budget, reserved)
    if batch == 0:
        sys.exit(f"顯示記憶體不足：{budget:.1f} GB 最長只能容納 {mem.max_seconds(budget, reserved) / 60:.1f} 分鐘的一段，"
                 "請以 -m 指定更短的分鐘數、關閉其他使用顯示卡的程式，或調高 -r")
    if cfg.parallel and cfg.parallel > batch:
        sys.exit(f"顯示記憶體不足：{budget:.1f} GB 在每段 {cfg.minutes:g} 分鐘時最多同時轉錄 {batch} 段，"
                 f"無法同時轉錄 {cfg.parallel} 段；請減少 -p、調高 -r，或以 -m 選擇較短的段長")
    if cfg.minutes > VERIFIED_MINUTES:
        log(f"⚠ 每段 {cfg.minutes:g} 分鐘超過已驗證的 {VERIFIED_MINUTES} 分鐘，品質尚未充分驗證；實測 30 分鐘會遺漏結尾")
    name = next((k for k, v in MODES.items() if v == cfg.minutes), None)
    return seconds, cfg.parallel or batch, (f"指定 {name}" if name else "指定分鐘數")


def resolve_output(audio: Path, output: str | None) -> Path:
    """未指定時為目前資料夾的 <錄音檔名>.md；指定資料夾時為該資料夾的 <錄音檔名>.md。"""
    name = f"{audio.stem}.md"
    if output is None:
        return Path.cwd() / name
    path = Path(output).expanduser()
    if path.is_dir() or output.endswith(("/", os.sep)):     # 以斜線結尾表示資料夾
        return path / name
    return path


def _confirm_overwrite(path: Path) -> bool:
    print(f"{path} 已存在，要覆蓋嗎？[y/N] ", end="", file=sys.stderr, flush=True)
    return sys.stdin.readline().strip().lower() in ("y", "yes")


def _check_writable(folder: Path) -> bool:
    try:
        with tempfile.TemporaryFile(dir=folder):
            return True
    except OSError:
        return False


def _save(path: Path, text: str):
    """先寫入同資料夾的暫存檔，完成後才取代目標檔；寫入失敗時既有檔案保持原狀。"""
    tmp = None
    try:
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")   # 名稱唯一，不會互相覆寫
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        os.replace(tmp, path)
    except OSError as e:
        sys.exit(f"無法寫入逐字稿（{e.strerror or type(e).__name__}）：{path}")
    finally:                        # 失敗或中斷時不留下含逐字稿內容的暫存檔
        if tmp and os.path.exists(tmp):
            os.unlink(tmp)


def main():
    for stream in (sys.stdout, sys.stderr):      # 不論系統預設編碼，畫面輸出一律使用 UTF-8
        stream.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) == 1:
        print(SHORT_HELP, end="")
        sys.exit(2)
    if len(sys.argv) == 2 and sys.argv[1] in UPDATE_FLAGS:     # mtt update、mtt -update、mtt --update
        sys.exit(update())
    try:
        _run(build_parser().parse_intermixed_args())
    except KeyboardInterrupt:
        log("\n已中斷")
        sys.exit(130)


def _run(args):
    if not IS_SOURCE_INSTALL:
        sys.exit("請從 clone 的專案資料夾安裝：uv tool install -e <專案資料夾> --python 3.12")
    cfg = load_settings(args)

    if not args.audio.is_file():
        sys.exit(f"找不到錄音檔：{args.audio}")
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            sys.exit(f"找不到 {tool}，請先安裝 ffmpeg")
    output = resolve_output(args.audio, args.output)
    if not output.parent.is_dir():
        sys.exit(f"輸出資料夾不存在：{output.parent}")
    if output.exists() and output.resolve() == args.audio.resolve():
        sys.exit(f"輸出檔與錄音檔相同，請指定其他檔名：{output}")
    if not _check_writable(output.parent):
        sys.exit(f"無法寫入輸出資料夾：{output.parent}")
    if output.exists() and not _confirm_overwrite(output):
        sys.exit("已取消，未覆蓋既有檔案")

    from .audio import duration, find_silences, fmt_time, plan_cuts, quietest_point, read_segment
    try:
        total = duration(args.audio)
    except (OSError, ValueError, RuntimeError):
        sys.exit(f"無法讀取錄音檔：{args.audio}")

    import torch
    if not torch.cuda.is_available():
        sys.exit("需要 NVIDIA 顯示卡（CUDA）")
    if torch.cuda.get_device_capability(0) < (8, 0):     # 模型以 bf16 運算，RTX 30 系列起才有原生支援
        sys.exit(f"需要 RTX 30 系列以後的 NVIDIA 顯示卡（目前為 {torch.cuda.get_device_name(0)}）")

    from .memory import GIB, MemoryModel
    from .weights import ensure_weights

    meeting = cfg.format == "meeting"
    asr_dir, speaker_dir = ensure_weights(WEIGHTS_DIR, log, need_speaker=meeting)
    mem = MemoryModel.from_model_dir(asr_dir)
    total_vram = torch.cuda.get_device_properties(0).total_memory / GIB
    free = torch.cuda.mem_get_info()[0] / GIB
    if cfg.max_vram_gb is None:
        budget, reserved = free, FREE_RESERVED_GIB
        vram_note = f"以剩餘空間 {free:.1f} GB 估算（總量 {total_vram:.1f} GB）"
    else:
        budget, reserved = min(cfg.max_vram_gb, total_vram), RESERVED_GIB
        if cfg.max_vram_gb > total_vram:
            log(f"⚠ -r {cfg.max_vram_gb:g} 超過顯示卡總量 {total_vram:.1f} GB，改以總量為上限")
        torch.cuda.set_per_process_memory_fraction(budget / total_vram)
        vram_note = f"上限 {budget:.1f} GB"
    seconds, batch, why = choose_segment(cfg, mem, budget, reserved)
    longest = seconds + TOLERANCE
    log(f"{why}：每段 {seconds / 60:g} 分鐘（±{TOLERANCE} 秒），同時轉錄 {batch} 段；"
        f"顯示記憶體{vram_note}，預估峰值 {mem.peak_gib(longest, batch):.1f} GB")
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
        transcriber = Transcriber(asr_dir, mem, log=log, decode=cfg.decode)
    except torch.cuda.OutOfMemoryError:
        sys.exit("顯示記憶體不足，無法載入模型：請調高 -r 或關閉其他使用顯示卡的程式")
    try:
        utterances = transcriber.transcribe(lambda s, e: read_segment(args.audio, s, e),
                                            list(zip(cuts, cuts[1:])), batch)
        peak = torch.cuda.max_memory_allocated() / GIB
    except torch.cuda.OutOfMemoryError:
        sys.exit("顯示記憶體不足：請關閉其他使用顯示卡的程式、調高 -r，或以 -m 選擇較短的段長")
    except subprocess.CalledProcessError:
        sys.exit(f"轉錄時無法讀取錄音檔：{args.audio}")
    finally:
        transcriber.close()
    if not utterances:
        sys.exit("沒有辨識到任何語音，未寫入逐字稿" + ("，既有檔案保持原狀" if output.exists() else ""))
    elapsed = (time.time() - t0) / 60
    if meeting:
        log(f"轉錄完成（{elapsed:.1f} 分鐘），對應各段說話人…")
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
        transcript = format_transcript(utterances, names)
    else:
        log(f"轉錄完成（{elapsed:.1f} 分鐘），{cfg.format} 格式略過聲紋對應")
        speakers = "不標註說話人"
        transcript = format_text(utterances) if cfg.format == "text" else format_plain(utterances)
    _save(output, transcript)
    failed = f"，⚠ {len(transcriber.failed)} 段未能完整轉錄（{'、'.join(transcriber.failed)}）" if transcriber.failed else ""
    log(f"完成：{output}（共 {(time.time() - t0) / 60:.1f} 分鐘，{speakers}，顯示記憶體峰值 {peak:.1f} GB）{failed}")


if __name__ == "__main__":
    main()
