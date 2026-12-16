# mtr 一鍵安裝（Windows）：在 PowerShell 執行
#   powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/xthywork/meeting-transcriber/main/install.ps1 | iex"
# 安裝缺少的 Git、ffmpeg、uv，下載專案到 $HOME\meeting-transcriber（已存在時更新），再以 uv 安裝 mtr。
# 環境變數 MTR_DIR 可指定專案資料夾位置。
& {
    $ErrorActionPreference = 'Stop'
    $repo = if ($env:MTR_REPO) { $env:MTR_REPO } else { 'https://github.com/xthywork/meeting-transcriber.git' }
    $dir = if ($env:MTR_DIR) { $env:MTR_DIR } else { Join-Path $HOME 'meeting-transcriber' }

    function Test-Command($name) { [bool](Get-Command $name -ErrorAction SilentlyContinue) }
    function Update-SessionPath {
        $env:Path = [Environment]::GetEnvironmentVariable('Path', 'Machine') + ';' +
                    [Environment]::GetEnvironmentVariable('Path', 'User')
    }
    function Invoke-Checked([scriptblock]$cmd, [string]$what) {
        & $cmd
        if ($LASTEXITCODE -ne 0) { throw "$what 失敗（結束代碼 $LASTEXITCODE）" }
    }
    function Install-Winget($id, $command) {
        if (Test-Command $command) { return }
        if (-not (Test-Command 'winget')) { throw "缺少 $command，且找不到 winget；請手動安裝後再執行" }
        Write-Host "安裝 $id"
        Invoke-Checked { winget install --id $id -e --accept-source-agreements --accept-package-agreements } "安裝 $id"
        Update-SessionPath
    }

    if (-not (Test-Command 'nvidia-smi')) {
        Write-Warning '找不到 nvidia-smi：mtr 需要 NVIDIA 顯示卡與 570 版以上的驅動程式，請確認已安裝驅動程式'
    }

    Install-Winget 'Git.Git' 'git'
    Install-Winget 'Gyan.FFmpeg' 'ffmpeg'

    if (-not (Test-Command 'uv')) {
        Write-Host '安裝 uv'
        Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression
        Update-SessionPath
    }

    if (Test-Path (Join-Path $dir '.git')) {
        Write-Host "更新 $dir"
        Invoke-Checked { git -C $dir pull --ff-only } '更新專案'
    } elseif (Test-Path $dir) {
        throw "$dir 已存在但不是 mtr 的專案資料夾，請移除或以 MTR_DIR 指定其他位置"
    } else {
        Write-Host "下載 mtr 至 $dir"
        Invoke-Checked { git clone $repo $dir } '下載專案'
    }

    Invoke-Checked { uv tool install -e $dir --python 3.12 } '安裝 mtr'
    uv tool update-shell | Out-Null

    Write-Host ''
    Write-Host '安裝完成。請關閉並重新開啟 PowerShell，執行 mtr -h 查看用法。'
    Write-Host '第一次轉錄時會自動下載模型（約 1.9 GB）。'
}
