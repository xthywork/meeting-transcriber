"""mtt --update：以 git 下載最新版，再以 uv 重新安裝（相依套件有變動時一併更新）。"""
import shutil
import subprocess
import sys
import tomllib

from . import __version__
from .config import PROJECT_DIR

FLAGS = ("update", "-update", "--update")


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(PROJECT_DIR), *args], capture_output=True, text=True,
                          encoding="utf-8", errors="replace")


def _project_version() -> str:
    return tomllib.loads((PROJECT_DIR / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]


def update() -> int:
    if not (PROJECT_DIR / ".git").is_dir():
        sys.exit(f"{PROJECT_DIR} 不是以 git 下載的專案資料夾，無法自動更新；請重新執行一鍵安裝的指令")
    for tool in ("git", "uv"):
        if not shutil.which(tool):
            sys.exit(f"找不到 {tool}，無法自動更新")

    if _git("rev-parse", "--abbrev-ref", "@{u}").returncode:      # 目前分支沒有對應的遠端分支
        branch = _git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
        sys.exit(f"目前在 {branch} 分支，沒有對應的遠端分支，無法自動更新；"
                 f"請先切換到 main（git -C \"{PROJECT_DIR}\" switch main）再更新")

    print(f"更新 {PROJECT_DIR}", file=sys.stderr, flush=True)
    before = _git("rev-parse", "HEAD").stdout.strip()
    pull = _git("pull", "--ff-only")
    if pull.returncode:
        sys.exit("無法下載最新版：\n" + (pull.stderr or pull.stdout).strip() +
                 "\n請先確認網路連線。若訊息提到檔案有修改或衝突，表示專案資料夾內的檔案曾被修改，"
                 f"可執行 git -C \"{PROJECT_DIR}\" status 查看是哪些檔案；需要保留的修改請先備份，再處理後重新更新")
    after = _git("rev-parse", "HEAD").stdout.strip()
    latest = _project_version()
    if before == after and __version__ == latest:
        print(f"已是最新版本（mtt {latest}）", file=sys.stderr)
        return 0

    # 可編輯安裝會直接使用新的程式碼，但版本資訊與相依套件需重新安裝才會更新
    cmd = ["uv", "tool", "install", "-e", str(PROJECT_DIR), "--python", "3.12",
           "--reinstall-package", "meeting-transcriber"]
    install = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if install.returncode:
        sys.exit("程式碼已更新，但重新安裝失敗：\n" + install.stderr.strip() +
                 "\n請關閉其他正在執行的 mtt 後執行：\n  " + " ".join(f'"{c}"' if " " in c else c for c in cmd))
    print(f"已更新：mtt {__version__} → {latest}", file=sys.stderr)
    return 0
