"""mtr：用 MOSS-Transcribe-Diarize 把多人會議錄音轉成標好說話人的逐字稿。"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("meeting-transcriber")
except PackageNotFoundError:     # 沒安裝、直接從原始碼跑
    __version__ = "0.0.0"
