"""mtr：在本機將多人會議錄音轉為標註說話人的逐字稿。"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("meeting-transcriber")
except PackageNotFoundError:     # 未安裝、直接從原始碼執行
    __version__ = "0.0.0"
