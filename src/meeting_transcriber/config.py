"""設定：指令參數 > 環境變數 > 目前資料夾的 .env > 專案資料夾的 .env > 預設值。"""
import argparse
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parents[2]
IS_SOURCE_INSTALL = (PROJECT_DIR / "pyproject.toml").exists()   # uv tool install -e 從原始碼安裝

# 每段長度（分鐘）；由長到短，自動選擇時依這個順序試
MODES = {"high": 15, "mid": 10, "low": 5, "fast": 3}
TOLERANCE = 30          # 切點可前後移動幾秒，在範圍內挑停頓最久處
AUTO_MIN_BATCH = 3      # 自動選擇：選第一個一次能並行至少 3 段的段長
VERIFIED_MINUTES = 15   # 實測穩定的最長段落；更長時模型可能提早結束、漏掉後段
VRAM_SHARE = 0.8        # 沒指定 -v 時，以顯卡總顯存的 80% 推算


@dataclass(frozen=True)
class Settings:
    minutes: float | None       # None = 依顯存自動選
    max_vram_gb: float | None   # None = 顯卡總顯存 × 80%
    parallel: int | None        # None = 依顯存推算
    min_silence: float
    weights_dir: Path


def _env(name: str) -> str | None:
    value = os.environ.get(name, "").strip()
    return value or None


def _number(raw: str, name: str, lo: float, hi: float) -> float:
    try:
        value = float(raw)
    except ValueError:
        raise SystemExit(f"{name}={raw!r} 不是數字")
    if not lo <= value <= hi:
        raise SystemExit(f"{name}={raw} 超出範圍（{lo:g} ~ {hi:g}）")
    return value


def _integer(raw: str, name: str) -> int:
    if not raw.isdigit() or int(raw) < 1:
        raise SystemExit(f"{name}={raw!r} 要是正整數")
    return int(raw)


def parse_mode(raw: str, name: str) -> float:
    if raw in MODES:
        return MODES[raw]
    if raw.replace(".", "", 1).isdigit():
        return _number(raw, name, 1, 1e6)
    raise SystemExit(f"{name}={raw!r} 要是 {'、'.join(MODES)} 或分鐘數")


def add_arguments(ap: argparse.ArgumentParser):
    modes = "、".join(f"{k} = {v} 分鐘" for k, v in MODES.items())
    ap.add_argument("-m", "--mode", metavar="模式",
                    help=f"每段長度：{modes}，或直接給分鐘數（例如 -m 7）。切點在 ±{TOLERANCE} 秒內挑停頓最久處。"
                         f"不指定就依顯存自動選：從 high 往下，選第一個一次能並行至少 {AUTO_MIN_BATCH} 段的。"
                         "段越短越快，但說話人越容易被拆成好幾個編號。環境變數 MTR_MODE")
    ap.add_argument("-v", "--max-vram", metavar="GB",
                    help="顯存用量上限（GB）：跑的時候不會超過，並以剛好用滿來推算一次跑幾段。"
                         f"不指定就以顯卡總顯存的 {VRAM_SHARE * 100:.0f}%% 推算。環境變數 MTR_MAX_VRAM_GB")
    ap.add_argument("-p", "--parallel", metavar="段數",
                    help="一次並行幾段（不指定就依顯存推算）。顯存放不下會直接報錯並告訴你最多幾段；"
                         "沒有 -m 時改選放得下這麼多段的最長段長。環境變數 MTR_PARALLEL")
    ap.add_argument("--min-silence", metavar="秒", help="停多久才算停頓（預設 0.5）。環境變數 MTR_MIN_SILENCE")
    ap.add_argument("--weights-dir", metavar="DIR", help="模型權重資料夾。環境變數 MTR_WEIGHTS_DIR")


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
