"""設定：指令參數 > 環境變數 > 目前資料夾的 .env > 專案資料夾的 .env > 預設值。"""
import argparse
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parents[2]
IS_SOURCE_INSTALL = (PROJECT_DIR / "pyproject.toml").exists()   # uv tool install -e 從原始碼安裝


@dataclass(frozen=True)
class Option:
    flag: str
    env: str
    default: float | None
    lo: float
    hi: float
    help: str


OPTIONS = {
    "max_vram_gb": Option("--max-vram", "MTR_MAX_VRAM_GB", None, 1, 1024,
                          "最多使用幾 GB 顯存（預設：整張顯卡）"),
    "segment_seconds": Option("--segment-seconds", "MTR_SEGMENT_SECONDS", None, 30, 3600,
                              "每段長度（秒）（預設：依顯存推算）"),
    "segment_tolerance": Option("--segment-tolerance", "MTR_SEGMENT_TOLERANCE", 30, 0, 600,
                                "切點可前後移動幾秒，在這範圍內挑停頓最久處切（預設 30）"),
    "min_silence": Option("--min-silence", "MTR_MIN_SILENCE", 0.5, 0.1, 5,
                          "停多久（秒）才算停頓（預設 0.5）"),
}


@dataclass(frozen=True)
class Settings:
    max_vram_gb: float | None
    segment_seconds: float | None
    segment_tolerance: float
    min_silence: float
    weights_dir: Path


def add_arguments(ap: argparse.ArgumentParser):
    for key, opt in OPTIONS.items():
        ap.add_argument(opt.flag, dest=key, type=float, metavar="N", help=f"{opt.help}；環境變數 {opt.env}")
    ap.add_argument("--weights-dir", type=Path, metavar="DIR",
                    help="模型權重資料夾；環境變數 MTR_WEIGHTS_DIR")


def load_settings(args: argparse.Namespace) -> Settings:
    load_dotenv(Path.cwd() / ".env", override=False)
    if IS_SOURCE_INSTALL:
        load_dotenv(PROJECT_DIR / ".env", override=False)

    values = {}
    for key, opt in OPTIONS.items():
        value, source = getattr(args, key), opt.flag
        if value is None and os.environ.get(opt.env, "").strip():
            raw, source = os.environ[opt.env].strip(), opt.env
            try:
                value = float(raw)
            except ValueError:
                raise SystemExit(f"{opt.env}={raw!r} 不是數字")
        if value is None:
            value = opt.default
        elif not opt.lo <= value <= opt.hi:
            raise SystemExit(f"{source}={value:g} 超出範圍（{opt.lo:g} ~ {opt.hi:g}）")
        values[key] = value

    if args.weights_dir:
        weights = args.weights_dir.expanduser()
    elif os.environ.get("MTR_WEIGHTS_DIR", "").strip():
        weights = Path(os.environ["MTR_WEIGHTS_DIR"].strip()).expanduser()
    elif IS_SOURCE_INSTALL:
        weights = PROJECT_DIR / "weights"
    else:
        weights = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "meeting-transcriber"

    return Settings(weights_dir=weights, **values)
