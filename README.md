# mtr：會議錄音轉逐字稿

`mtr` 在本機將多人會議錄音轉為逐字稿，並標註每句話的說話人。

```
[00:14] P02：这个版本下周可以上线吗？
[00:17] P01：可以，测试上周已经做完了。
[00:21] P03：那我先通知客服准备说明文件。
```

- 每次換人說話時換行，行首為時間與說話人編號。
- P01、P02 等編號代表不同的人，整場會議一致；P01 為說話時間最長的人，依此類推。
- 錄音全程在本機處理，不會上傳；第一次執行下載模型後，轉錄過程不需連網。
- 逐字稿主要供 ChatGPT、Claude 等語言模型摘要或整理使用，因此輸出為純文字，不另行排版或分段。

2 小時的會議，在 12 GB 顯示卡（例如 RTX 3060）上約需 5~11 分鐘，在 16 GB 顯示卡（例如 RTX 5070 Ti）上約需 3~8 分鐘。

---

## 系統需求

| 項目 | 說明 |
|---|---|
| 作業系統 | Linux 或 Windows 10／11（64 位元） |
| NVIDIA 顯示卡 | 顯示記憶體至少約 4 GB，建議 12 GB；需安裝 570 版以上的 NVIDIA 驅動程式 |
| [Git](https://git-scm.com/) | 用於下載 `mtr` |
| [ffmpeg](https://ffmpeg.org/) | 用於讀取錄音檔 |
| [uv](https://docs.astral.sh/uv/) | 用於安裝 `mtr` 與所需的 Python 套件 |

## 安裝

### 一鍵安裝

會自動安裝缺少的 Git、ffmpeg、uv，將專案下載到家目錄的 `meeting-transcriber` 資料夾，再安裝 `mtr`。
NVIDIA 驅動程式需自行安裝。

**Linux**（Ubuntu／Debian；其他發行版請先自行安裝 git 與 ffmpeg）：

```bash
curl -LsSf https://raw.githubusercontent.com/xthywork/meeting-transcriber/main/install.sh | sh
```

**Windows**（在 PowerShell 執行）：

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/xthywork/meeting-transcriber/main/install.ps1 | iex"
```

完成後關閉並重新開啟終端機，即可使用 `mtr`。
要放在其他位置時，先將環境變數 `MTR_DIR` 設為該資料夾再執行。
已安裝過時再執行一次，會更新至最新版本。

### 手動安裝

#### Linux

```bash
sudo apt install git ffmpeg                       # Ubuntu；其他發行版請使用對應的套件管理工具
curl -LsSf https://astral.sh/uv/install.sh | sh   # 安裝 uv
```

開啟新的終端機，再執行：

```bash
git clone https://github.com/xthywork/meeting-transcriber.git ~/meeting-transcriber
uv tool install -e ~/meeting-transcriber --python 3.12
```

#### Windows

在 PowerShell 執行：

```powershell
winget install Git.Git
winget install Gyan.FFmpeg
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"   # 安裝 uv
```

關閉 PowerShell 後重新開啟，再執行：

```powershell
git clone https://github.com/xthywork/meeting-transcriber.git $HOME\meeting-transcriber
uv tool install -e $HOME\meeting-transcriber --python 3.12
uv tool update-shell
```

再次關閉並重新開啟 PowerShell 後，即可使用 `mtr`。

### 模型

第一次執行時會自動下載兩個模型（共約 1.9 GB），之後不需再下載。下載過程會顯示進度；中斷後重新執行會從中斷處繼續。
設定 Hugging Face 的 `HF_TOKEN` 環境變數可提高下載速率上限。

- **轉錄模型**（約 1.8 GB）：將語音轉為文字，並區分同一段內的說話人。
- **聲紋模型**（約 80 MB）：判斷不同段的聲音是否屬於同一人。

### 檔案存放位置

| 內容 | 位置 |
|---|---|
| 程式碼 | 專案資料夾 |
| 模型、下載暫存檔、顯示卡驅動的編譯快取 | 專案資料夾內的 `weights/`（不納入 git） |
| 設定檔 | 專案資料夾內的 `.env`（選用，不納入 git） |
| Python 與相關套件（約 7 GB） | 由 uv 管理，執行 `uv tool dir` 可查看位置 |
| 逐字稿 | 執行時指定的位置，預設為目前所在的資料夾 |

`mtr` 執行時只會寫入 `weights/` 與逐字稿，不會寫入系統的其他位置。

### 搬移與移除

`mtr` 直接執行專案資料夾內的程式碼，安裝後請勿移動或重新命名專案資料夾。
需要搬移時，搬移後在新位置重新執行 `uv tool install -e <專案資料夾> --python 3.12`。

移除時執行 `uv tool uninstall meeting-transcriber`，再刪除專案資料夾。
uv 會保留下載過的套件以加快日後安裝；如需釋放空間，執行 `uv cache prune`。

### 更新

在專案資料夾內執行 `git pull`，或重新執行一鍵安裝的指令。

---

## 使用方式

```
mtr 錄音檔 [輸出檔] [選項]
```

基本用法（不需任何設定）：

```bash
mtr 會議.m4a
```

完成後，**目前所在的資料夾**會產生 `會議.md`，即為逐字稿。
錄音檔支援 mp3、m4a、wav、mp4 等 ffmpeg 可讀取的格式；可以寫檔名，也可以寫完整路徑。

### 輸出檔

| 寫法 | 逐字稿存檔位置 |
|---|---|
| `mtr 會議.m4a` | 目前資料夾的 `會議.md` |
| `mtr 會議.m4a 週會.md` | 目前資料夾的 `週會.md` |
| `mtr 會議.m4a 紀錄/` | `紀錄` 資料夾內的 `會議.md` |
| `mtr 會議.m4a 紀錄/週會.md` | `紀錄` 資料夾內的 `週會.md` |

- 輸出的資料夾必須已經存在。
- 輸出檔已存在時，會先詢問是否覆蓋（`[y/N]`）；輸入 `y` 才會覆蓋，直接按 Enter 則取消。
- 逐字稿一律以 UTF-8 編碼、LF 換行存檔，在 Linux 與 Windows 上內容完全相同。

### 常用選項

| 選項 | 說明 | 範例 |
|---|---|---|
| `-m` | 每段長度（見下一節） | `-m fast`、`-m 7` |
| `-p` | 同時轉錄的段數 | `-p 4` |
| `-r` | 顯示記憶體用量上限（GB） | `-r 10` |
| `-h` | 顯示簡短說明 | |
| `-help` | 顯示詳細說明 | |
| `-v` | 顯示版本 | |

選項可放在錄音檔與輸出檔的前面、中間或後面。
顯示記憶體相關數值的 GB 均指 GiB（1 GiB = 1024³ bytes），與程式輸出一致。

範例：

```bash
mtr 會議.m4a -m fast                  # 速度優先
mtr 會議.m4a -m high                  # 說話人辨識準確度優先
mtr -m 7 -r 10 會議.m4a 逐字稿.md      # 每段 7 分鐘，顯示記憶體上限 10 GB
mtr 會議.m4a 紀錄/ -m fast -p 4       # 每段 5 分鐘，同時轉錄 4 段，存到 紀錄/會議.md
```

### 速度與準確度（-m）

`mtr` 會將錄音切成多段，同時轉錄以提高速度。
段越短，可同時轉錄的段數越多，速度越快；但每段內各人的語音較少，
跨段辨認同一位說話人的難度提高，同一人較可能被分成多個編號。

| `-m` | 每段長度 | RTX 3060 12 GB | RTX 5070 Ti 16 GB | 說話人辨識 |
|---|---|---|---|---|
| `high` | 15 分鐘 | 3 段，約 11 分鐘 | 4 段，約 8 分鐘 | 最準確 |
| `mid` | 10 分鐘 | 4 段，約 8 分鐘 | 6 段，約 6 分鐘 | 準確，偶有零星編號 |
| `fast` | 5 分鐘 | 8 段，約 5 分鐘 | 12 段，約 3 分鐘 | 會出現數個只有幾句話的編號 |
| 數字 | 指定分鐘數 | | | 見下方說明 |

表內為 2 小時會議的所需時間，以及顯示卡未被其他程式占用、未指定 `-r`、`-p` 時同時轉錄的段數（兩張顯示卡使用不同的會議錄音實測）。

三種模式轉出的文字內容同樣完整，差別只在說話人編號的準確度。切點一律選在說話停頓處，以保持句子完整。

未指定 `-m` 時，依可用的顯示記憶體選擇段長：7 GB 以上選擇 `high`；不足 7 GB 時選擇 `mid`，
可同時轉錄 2 段以上，比 `high` 只能轉錄 1 段快；連 `mid` 都容納不下時選擇 `fast`。

以數字指定時建議不超過 15 分鐘。以 RTX 5070 Ti 實測：每段 20 分鐘時，模型較常連續重複同一個字，
需要重新轉錄而使總時間增加約 3 倍；每段 30 分鐘時，模型會提早結束，遺漏段落結尾數分鐘的內容，且不會顯示提示。

### 顯示記憶體（-r）與同時轉錄段數（-p）

- **未指定 `-r`**：以程式啟動時顯示卡的剩餘空間估算同時轉錄的段數，不設硬性上限；其他程式（例如桌面環境、瀏覽器）已占用的部分不計入。執行中其他程式又占用而不足時，會自動將同時轉錄的段數減半。
- **指定 `-r 10`**：PyTorch 配置的顯示記憶體上限為 10 GB，並以此估算段數。
- **未指定 `-p`**：由程式估算同時轉錄的段數。
- **指定 `-p 4`**：同時轉錄 4 段；顯示記憶體容納不下時，會顯示錯誤與可容納的段數。

以上選項也可寫入設定檔，請見下方「設定檔」一節。

---

## 運作方式

1. **偵測停頓**：掃描整份錄音，找出所有無人說話的停頓。
   以整份錄音最安靜的 10% 作為背景聲，音量在背景聲 + 2 dB 以內且持續 0.5 秒以上者視為停頓，因此背景吵雜的錄音同樣適用。
2. **切段**：依選定的段長切段，切點選在前後 30 秒內最長的停頓。
   若範圍內沒有停頓，則改切在範圍內音量最低的 0.5 秒處。
3. **轉錄**：將多段同時送入轉錄模型，輸出每句話的時間、內容，以及該段內的說話人編號。
4. **檢查結果**：模型偶爾會連續重複同一個字。偵測到時會調整參數重新轉錄；
   仍失敗則將該段切半再轉錄。若最終仍失敗，會保留現有結果並在畫面上提示。
5. **對應說話人**：模型僅能區分同一段內的說話人，無法判斷不同段的說話人是否為同一人。
   程式會擷取每位說話人的聲紋，合併相似的聲紋，再統一編為 P01、P02……
   同一段內的不同編號一律視為不同人。
6. **存檔**：將逐字稿寫入輸出檔；轉錄完成後即將模型從顯示卡卸載。

---

## 常見問題

**出現「顯示記憶體不足」時該怎麼做？**
訊息會說明目前的限制與建議的調整方式。可以：
- 關閉其他使用顯示卡的程式（遊戲、其他 AI 工具等）；
- 以 `-m` 選擇較短的段長，例如 `-m fast`；
- 減少 `-p`；
- 確定沒有其他程式使用顯示卡時，以 `-r` 調高上限。

**逐字稿出現只有一兩句話的 P06、P07？**
某人在某一段只說了很短的話時，聲紋不足以辨認，會被視為新的說話人。
改用 `-m high` 可以減少這種情況。

**出現「找不到 mtr」？**
執行 `uv tool update-shell`，關閉終端機後重新開啟。

**是否支援沒有 NVIDIA 顯示卡的電腦？**
目前僅支援配備 NVIDIA 顯示卡的 Linux 與 Windows 電腦。

---

## 進階：段長與段數的計算方式

### 可同時轉錄的段數

上方為可用的顯示記憶體（GB；指定 `-r` 時為 `-r`，未指定時為剩餘空間），左側為每段長度，表內為可同時轉錄的段數：

| 每段長度 ＼ `-r` | 4 | 6 | 8 | 10 | 12 | 16 | 20 | 24 | 32 |
|---|---|---|---|---|---|---|---|---|---|
| 5 分（fast） | **1** | 3 | 5 | 7 | 9 | 12 | 16 | 20 | 28 |
| 10 分（mid） | — | **1** | 2 | 3 | 4 | 6 | 8 | 10 | 14 |
| 15 分（high） | — | 1 | **1** | **2** | **3** | **4** | **6** | **7** | **10** |

- **粗體**為未指定 `-m` 時自動選擇的段長：可用量 7 GB 以上選擇 high；不足 7 GB 時從 mid 往下，選擇第一個容納得下的段長。
  指定 `-p` 時，改為選擇第一個可容納 `-p` 段的段長（同樣在不足 7 GB 時不選擇 high）。
- —：連一段都容納不下。
- 未指定 `-r` 時，可用量為程式啟動時顯示卡的剩餘空間，程式開始時會顯示這個數值。
  顯示卡未被其他程式占用時，剩餘空間約為標示容量的 95%（RTX 5070 Ti 為 15.2 GB）；
  可用量介於兩欄之間時，以較小的一欄為準。

### 計算方式與實測對照

```
段數 =（可用量 − 0.6 GB − 1.69 GB）÷ 每段用量，無條件捨去
```

- **0.6 GB**：CUDA 執行環境本身的用量（約 0.3~0.4 GB），以及預留給記憶體碎片的空間。
- **1.69 GB**：轉錄模型權重載入顯示卡後的大小。
- **每段用量**：以最長可能的長度（段長 + 30 秒）計算，5 / 10 / 15 分分別為 1.06 / 2.00 / 2.94 GB。
  計算細節見 `src/meeting_transcriber/memory.py`，參數皆讀取自模型設定檔。

估算值（權重 + 段數 × 每段用量）與 PyTorch 實際配置的峰值：

| 顯示卡 | 設定 | 估算 | 實測 |
|---|---|---|---|
| RTX 3060 12 GB | 10 分 × 3 段 | 7.7 GB | 7.5 GB |
| RTX 3060 12 GB | 10 分 × 4 段 | 9.7 GB | 9.7 GB |
| RTX 3060 12 GB | 15 分 × 3 段 | 10.5 GB | 10.1 GB |
| RTX 5070 Ti 16 GB | 5 分 × 3 段 | 4.9 GB | 4.8 GB |
| RTX 5070 Ti 16 GB | 10 分 × 3 段 | 7.7 GB | 7.5 GB |
| RTX 5070 Ti 16 GB | 15 分 × 3 段 | 10.5 GB | 10.3 GB |
| RTX 5070 Ti 16 GB | 5 分 × 9 段 | 11.2 GB | 10.9 GB |
| RTX 5070 Ti 16 GB | 3 分 × 14 段 | 11.3 GB | 11.0 GB |
| RTX 5070 Ti 16 GB | 10 分 × 5 段 | 11.7 GB | 11.4 GB |
| RTX 5070 Ti 16 GB | 15 分 × 4 段 | 13.5 GB | 13.2 GB |
| RTX 5070 Ti 16 GB | 10 分 × 6 段 | 13.7 GB | 13.3 GB |
| RTX 5070 Ti 16 GB | 5 分 × 12 段 | 14.4 GB | 14.0 GB |

實測值均未超過估算值加上 0.6 GB 的預留空間。
執行中若顯示記憶體不足（例如其他程式臨時占用），程式會自動將同時轉錄的段數減半並繼續執行。

---

## 設定檔

將 `.env.example` 複製為 `.env`，移除所需項目行首的 `#` 後修改，即可省去每次輸入選項：

| 選項 | 設定名稱 | 預設值 |
|---|---|---|
| `-m` | `MTR_MODE` | 依顯示卡自動選擇 |
| `-r` | `MTR_MAX_VRAM_GB` | 以顯示卡的剩餘空間估算 |
| `-p` | `MTR_PARALLEL` | 自動估算 |
| `--min-silence` | `MTR_MIN_SILENCE` | 0.5（停頓的最短秒數） |

`.env` 須放在專案資料夾內；在任何資料夾執行 `mtr` 都使用同一份設定。
同一項設定出現在多處時，優先順序如下：
指令參數 → 環境變數 → 專案資料夾的 `.env` → 預設值。

---

## 開發

測試涵蓋不需要顯示卡的部分（切段、顯示記憶體估算、參數解析），不需安裝 PyTorch：

```bash
uv run --no-project --python 3.12 --with pytest --with numpy --with python-dotenv env PYTHONPATH=src pytest
```

版本更新內容記錄於 [CHANGELOG.md](CHANGELOG.md)。

---

## 授權

Copyright 2026 xthywork

`mtr` 以 [Apache License 2.0](LICENSE) 授權，條款詳見 LICENSE。

- `src/meeting_transcriber/moss/` 內的程式碼來自
  [OpenMOSS-Team/MOSS-Transcribe-Diarize](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize)（revision 10304d9），
  採 Apache License 2.0，各檔案開頭註明來源與修改情形。
- 執行時下載的轉錄模型（[MOSS-Transcribe-Diarize](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize)）
  與聲紋模型（[speechbrain/spkrec-ecapa-voxceleb](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb)）
  皆採 Apache License 2.0，不包含在本 repo 中。
