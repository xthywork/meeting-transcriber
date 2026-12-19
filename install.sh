#!/bin/sh
# mtt 一鍵安裝（Linux）：
#   curl -LsSf https://raw.githubusercontent.com/xthywork/meeting-transcriber/main/install.sh | sh
# 安裝缺少的 git、ffmpeg、uv，下載專案到 ~/meeting-transcriber（已存在時更新），再以 uv 安裝 mtt。
# 環境變數 MTT_DIR 可指定專案資料夾位置。
set -eu

main() {
    repo="${MTT_REPO:-https://github.com/xthywork/meeting-transcriber.git}"
    dir="${MTT_DIR:-$HOME/meeting-transcriber}"

    if ! command -v nvidia-smi >/dev/null 2>&1; then
        echo "⚠ 找不到 nvidia-smi：mtt 需要 NVIDIA 顯示卡與 570 版以上的驅動程式，請確認已安裝驅動程式"
    fi

    missing=""
    command -v git >/dev/null 2>&1 || missing="$missing git"
    command -v ffmpeg >/dev/null 2>&1 || missing="$missing ffmpeg"
    if [ -n "$missing" ]; then
        if command -v apt-get >/dev/null 2>&1; then
            echo "安裝$missing（需要輸入系統管理員密碼）"
            sudo apt-get update
            # shellcheck disable=SC2086
            sudo apt-get install -y $missing
        else
            echo "缺少$missing，請以系統的套件管理工具安裝後再執行本腳本" >&2
            exit 1
        fi
    fi

    if ! command -v uv >/dev/null 2>&1; then
        echo "安裝 uv"
        curl -LsSf https://astral.sh/uv/install.sh | sh
        PATH="$HOME/.local/bin:$PATH"
        export PATH
    fi

    if [ -d "$dir/.git" ]; then
        echo "更新 $dir"
        git -C "$dir" pull --ff-only
    elif [ -e "$dir" ]; then
        echo "$dir 已存在但不是 mtt 的專案資料夾，請移除或以 MTT_DIR 指定其他位置" >&2
        exit 1
    else
        echo "下載 mtt 至 $dir"
        git clone "$repo" "$dir"
    fi

    uv tool install -e "$dir" --python 3.12
    uv tool update-shell >/dev/null 2>&1 || true

    echo
    echo "安裝完成。請開啟新的終端機，執行 mtt -h 查看用法。"
    echo "第一次轉錄時會自動下載模型（約 1.9 GB）。"
}

main "$@"
