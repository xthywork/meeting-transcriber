"""設定：指令參數 > 環境變數 > 專案資料夾的 .env > 預設值。"""
import argparse
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parents[2]
IS_SOURCE_INSTALL = (PROJECT_DIR / "pyproject.toml").exists()   # 以 uv tool install -e 從 clone 的資料夾安裝
WEIGHTS_DIR = PROJECT_DIR / "weights"   # 模型權重與下載暫存一律放在專案資料夾內

# 每段長度（分鐘），由長到短；自動選擇時依此順序
MODES = {"high": 15, "mid": 10, "fast": 5}
TOLERANCE = 30          # 切點可前後移動的秒數，在範圍內選擇最長的停頓
HIGH_MIN_GIB = 7        # 自動選擇：可用量不足 7 GB 時不選 high，從 mid 開始
VERIFIED_MINUTES = 15   # 已驗證的最長段長；實測 30 分鐘會遺漏結尾
# 解碼方式：spec 推測解碼（預設）、graph 逐字 CUDA Graph（1.0.0）、hf Transformers generate（最慢）
DECODES = ("spec", "graph", "hf")
FORMATS = ("meeting", "text", "plain")


@dataclass(frozen=True)
class Settings:
    minutes: float | None       # None：依顯示記憶體自動選擇
    max_vram_gb: float | None   # None：啟動時顯示卡的剩餘空間
    parallel: int | None        # None：依顯示記憶體估算
    min_silence: float
    decode: str                 # DECODES 之一
    format: str                 # FORMATS 之一


def _env(name: str) -> str | None:
    value = os.environ.get(name, "").strip()
    return value or None


def _number(raw: str, name: str, lo: float, hi: float) -> float:
    try:
        value = float(raw)
    except ValueError:
        raise SystemExit(f"{name} 的值「{raw}」不是數字")
    if not lo <= value <= hi:
        raise SystemExit(f"{name} 的值 {raw} 超出範圍（{lo:g}～{hi:g}）")
    return value


def _integer(raw: str, name: str) -> int:
    if not raw.isdigit() or int(raw) < 1:
        raise SystemExit(f"{name} 必須是正整數（目前為「{raw}」）")
    return int(raw)


def parse_mode(raw: str, name: str) -> float:
    if raw in MODES:
        return MODES[raw]
    if raw.replace(".", "", 1).isdigit():
        return _number(raw, name, 1, 120)
    raise SystemExit(f"{name} 必須是 {'、'.join(MODES)} 或分鐘數（目前為「{raw}」）")


def add_arguments(ap: argparse.ArgumentParser):
    modes = "、".join(f"{k}（{v}\u00a0分鐘）" for k, v in MODES.items())
    ap.add_argument("-m", "--mode", metavar="模式",
                    help=f"每段長度：{modes}，或分鐘數（例如 -m 7）。切點選在 ±{TOLERANCE} 秒內最長的停頓。"
                         "未指定時依顯示記憶體自動選擇：可用量 7\u00a0GB 以上用 high，不足時用 mid，容納不下 mid 時用 fast。"
                         "段越短速度越快，但同一說話人越容易被分成多個編號。環境變數 MTT_MODE")
    ap.add_argument("-r", "--max-vram", metavar="GB",
                    help="顯示記憶體用量上限（GB），並以此估算同時轉錄的段數。"
                         "未指定時以啟動時顯示卡的剩餘空間估算。環境變數 MTT_MAX_VRAM_GB")
    ap.add_argument("-p", "--parallel", metavar="段數",
                    help="同時轉錄的段數（未指定時依顯示記憶體估算）。容納不下時會顯示錯誤與可容納的段數；"
                         "未指定 -m 時改選可容納該段數的最長段長。環境變數 MTT_PARALLEL")
    ap.add_argument("--min-silence", metavar="秒", help="停頓的最短秒數（預設 0.5）。環境變數 MTT_MIN_SILENCE")
    ap.add_argument("-d", "--decode", metavar="方式",
                    help="解碼方式：spec（推測解碼，預設）、graph（1.0.0 的逐字解碼）、hf（一般解碼，最慢）。"
                         "spec 發生錯誤時會自動依序改用 graph、hf；在其他顯示卡上遇到問題時可用 -d graph 排除。環境變數 MTT_DECODE")
    ap.add_argument("-f", "--format", metavar="格式",
                    help="輸出格式：meeting（預設，換人換行，標註時間與說話人）、text（每句一行，只標註時間）、"
                         "plain（只留正文，依換人、停頓與長度分段）。text 與 plain 略過聲紋對應。環境變數 MTT_FORMAT")


def load_settings(args: argparse.Namespace) -> Settings:
    load_dotenv(PROJECT_DIR / ".env", override=False)

    def pick(arg, flag, env):
        return (arg, flag) if arg else (_env(env), env)

    mode_raw, mode_name = pick(args.mode, "-m", "MTT_MODE")
    vram_raw, vram_name = pick(args.max_vram, "-r", "MTT_MAX_VRAM_GB")
    parallel_raw, parallel_name = pick(args.parallel, "-p", "MTT_PARALLEL")
    silence_raw, silence_name = pick(args.min_silence, "--min-silence", "MTT_MIN_SILENCE")
    decode_raw, decode_name = pick(args.decode, "-d", "MTT_DECODE")
    if decode_raw and decode_raw not in DECODES:
        raise SystemExit(f"{decode_name} 必須是 {'、'.join(DECODES)}（目前為「{decode_raw}」）")
    format_raw, format_name = pick(args.format, "-f", "MTT_FORMAT")
    if format_raw and format_raw not in FORMATS:
        raise SystemExit(f"{format_name} 必須是 {'、'.join(FORMATS)}（目前為「{format_raw}」）")

    return Settings(
        minutes=parse_mode(mode_raw, mode_name) if mode_raw else None,
        max_vram_gb=_number(vram_raw, vram_name, 1, 1024) if vram_raw else None,
        parallel=_integer(parallel_raw, parallel_name) if parallel_raw else None,
        min_silence=_number(silence_raw, silence_name, 0.1, 5) if silence_raw else 0.5,
        decode=decode_raw or "spec",
        format=format_raw or "meeting",
    )
