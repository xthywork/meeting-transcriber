"""設定：指令參數 > 環境變數 > 目前資料夾的 .env > 專案資料夾的 .env > 預設值。"""
import argparse
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parents[2]
IS_SOURCE_INSTALL = (PROJECT_DIR / "pyproject.toml").exists()   # 以 uv tool install -e 從原始碼安裝

# 每段長度（分鐘），由長到短；自動選擇時依此順序
MODES = {"high": 15, "mid": 10, "low": 5, "fast": 3}
TOLERANCE = 30          # 切點可前後移動的秒數，在範圍內選擇最長的停頓
AUTO_MIN_BATCH = 3      # 自動選擇：選第一個可同時轉錄至少 3 段的段長
VERIFIED_MINUTES = 15   # 已驗證的最長段長；更長時可能遺漏後段內容
VRAM_SHARE = 0.8        # 未指定 -v 時，以顯示卡總量的 80% 估算


@dataclass(frozen=True)
class Settings:
    minutes: float | None       # None：依顯示記憶體自動選擇
    max_vram_gb: float | None   # None：顯示卡總量 × 80%
    parallel: int | None        # None：依顯示記憶體估算
    min_silence: float
    weights_dir: Path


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
                         f"未指定時依顯示記憶體自動選擇：從 high 依序往下，選第一個可同時轉錄至少\u00a0{AUTO_MIN_BATCH}\u00a0段的段長。"
                         "段越短速度越快，但同一說話人越容易被分成多個編號。環境變數 MTR_MODE")
    ap.add_argument("-v", "--max-vram", metavar="GB",
                    help="顯示記憶體用量上限（GB），並以此估算同時轉錄的段數。"
                         f"未指定時以顯示卡總量的 {VRAM_SHARE * 100:.0f}%% 估算。環境變數 MTR_MAX_VRAM_GB")
    ap.add_argument("-p", "--parallel", metavar="段數",
                    help="同時轉錄的段數（未指定時依顯示記憶體估算）。容納不下時會顯示錯誤與可容納的段數；"
                         "未指定 -m 時改選可容納該段數的最長段長。環境變數 MTR_PARALLEL")
    ap.add_argument("--min-silence", metavar="秒", help="停頓的最短秒數（預設 0.5）。環境變數 MTR_MIN_SILENCE")
    ap.add_argument("--weights-dir", metavar="資料夾", help="模型權重資料夾。環境變數 MTR_WEIGHTS_DIR")


def load_settings(args: argparse.Namespace) -> Settings:
    load_dotenv(Path.cwd() / ".env", override=False)
    if IS_SOURCE_INSTALL:
        load_dotenv(PROJECT_DIR / ".env", override=False)

    def pick(arg, flag, env):
        return (arg, flag) if arg else (_env(env), env)

    mode_raw, mode_name = pick(args.mode, "-m", "MTR_MODE")
    vram_raw, vram_name = pick(args.max_vram, "-v", "MTR_MAX_VRAM_GB")
    parallel_raw, parallel_name = pick(args.parallel, "-p", "MTR_PARALLEL")
    silence_raw, silence_name = pick(args.min_silence, "--min-silence", "MTR_MIN_SILENCE")

    if args.weights_dir or _env("MTR_WEIGHTS_DIR"):
        weights = Path(args.weights_dir or _env("MTR_WEIGHTS_DIR")).expanduser()
    elif IS_SOURCE_INSTALL:
        weights = PROJECT_DIR / "weights"
    else:
        weights = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "meeting-transcriber"

    return Settings(
        minutes=parse_mode(mode_raw, mode_name) if mode_raw else None,
        max_vram_gb=_number(vram_raw, vram_name, 1, 1024) if vram_raw else None,
        parallel=_integer(parallel_raw, parallel_name) if parallel_raw else None,
        min_silence=_number(silence_raw, silence_name, 0.1, 5) if silence_raw else 0.5,
        weights_dir=weights,
    )
