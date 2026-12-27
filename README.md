# mtt：會議錄音轉逐字稿

`mtt` 在本機將多人會議錄音轉為逐字稿，預設標註時間與說話人。

```
[00:14] P02：這個版本下周可以上線嗎？
[00:17] P01：可以，測試上周已經做完了。
[00:21] P03：那我先通知客服準備說明文件。
```

- 每次換人說話時換行，行首為時間與說話人編號。
- P01、P02 等編號代表不同的人，整場會議一致。
- 第一次執行下載模型後，轉錄過程在本機處理，不需連網。
- 若不需要說話人編號，可用 `-f text` 逐句標註時間，或用 `-f plain` 只保留分段的正文。
- 逐字稿主要供大型語言模型（LLM）摘要或整理使用。`mtt` 不翻譯，也不做同音字修正，`plain` 只依規則分段。

轉錄時間：

- 2 小時的會議，在 16 GB 顯示卡（例如 RTX 5070 Ti）上約需 2-3.5 分鐘；在 12 GB 顯示卡（例如 RTX 3060）上約需 5-11 分鐘（0.8.0 加速前的實測）。
- 8 GB 含以上顯卡即可選用最高品質模式輸出，轉錄速度效率取決於VRAM大小。

---

## 轉錄流程

1. **偵測停頓、切段**\
   程式會根據切片指定長度＋-30秒鐘找出停頓的地方切斷。
   - 計算方式：以整份錄音最安靜的 10% 作為背景聲，音量在背景聲 + 2 dB 以內且持續 0.5 秒以上者視為停頓。
   - 若範圍內沒有停頓，則改切在範圍內音量最低的 0.5 秒處。

2. **轉錄**\
   將多段同時送入轉錄模型，輸出每句話的時間、內容，以及該段內的說話人編號。
   - 解碼時先依該段已寫出的內容猜接下來的幾個字，模型一次核對多個位置，連續猜對幾個，就一次多前進幾個字；每個字仍由模型決定。
   - 以 `-d graph` 可改回 1.0.0 的解碼方式。

3. **檢查結果**\
   模型偶爾會卡住，不斷重複同一個字。
   - 偵測到時會調整參數重新轉錄；仍失敗則將該段切半再轉錄。
   - 若最終仍失敗，會保留現有結果並在畫面上提示。

4. **對應說話人（僅 `meeting` 格式）**\
   模型僅能區分同一段內的說話人，無法判斷不同段的說話人是否為同一人。
   - 程式會擷取每位說話人的聲紋，合併相似的聲紋，再統一編為 P01、P02……

5. **存檔**\
   將逐字稿寫入輸出檔；轉錄完成後即將模型從顯示卡卸載。

---

## 系統需求

| 項目 | 說明 |
|---|---|
| 作業系統 | Linux（64 位元） |
| NVIDIA 顯示卡 | RTX 30 系列以後；顯示記憶體至少約 4 GB，建議 8 GB以上；需安裝 570 版以上的 NVIDIA 驅動程式 |
| [Git](https://git-scm.com/) | 用於下載 `mtt` |
| [ffmpeg](https://ffmpeg.org/) | 用於讀取錄音檔 |
| [uv](https://docs.astral.sh/uv/) | 用於安裝 `mtt` 與所需的 Python 套件 |

---

## 安裝

### 一鍵安裝

會自動安裝缺少的 Git、ffmpeg、uv，將專案下載到家目錄的 `meeting-transcriber` 資料夾，再安裝 `mtt`。
NVIDIA 驅動程式需自行安裝。

Ubuntu／Debian 可直接執行；其他發行版請先自行安裝 git 與 ffmpeg：

```bash
curl -LsSf https://raw.githubusercontent.com/xthywork/meeting-transcriber/main/install.sh | sh
```

安裝之後：

- 完成後關閉並重新開啟終端機，即可使用 `mtt`。
- 要放在其他位置時，先將環境變數 `MTT_DIR` 設為該資料夾再執行。
- 已安裝過時再執行一次，會更新至最新版本。

### 更新

- **自動更新**：下載最新版並重新安裝，相依套件有變動時一併更新。

  ```bash
  mtt --update
  ```

- **從 0.x 版更新**：1.0.0 起指令由 `mtr` 改名為 `mtt`（Ubuntu 內建同名的網路診斷工具 `mtr`）。
  執行舊的 `mtr --update` 更新後，改用 `mtt`；環境變數與 `.env` 的 `MTR_` 開頭也改為 `MTT_`。
- **手動更新**：重新執行一鍵安裝的指令。
  - 若在專案資料夾內自行執行 `git pull`，之後需再執行 `uv tool install -e <專案資料夾> --python 3.12 --reinstall-package meeting-transcriber`，版本資訊與相依套件才會更新。

### 模型

- 第一次執行時會自動下載轉錄模型，首次使用 `meeting` 格式時也會下載聲紋模型（兩者共約 1.9 GB）。
- 下載過程會顯示進度；中斷後重新執行會從中斷處繼續。
- 設定 Hugging Face 的 `HF_TOKEN` 環境變數可提高下載速率上限。

| 模型 | 用途 | 大小 | 下載來源 |
|---|---|---|---|
| 轉錄模型 MOSS-Transcribe-Diarize | 將語音轉為文字，並區分同一段內的說話人 | 約 1.8 GB | [OpenMOSS-Team/MOSS-Transcribe-Diarize](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize) |
| 聲紋模型 ECAPA-TDNN | 判斷不同段的聲音是否屬於同一人 | 約 80 MB | [speechbrain/spkrec-ecapa-voxceleb](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) |

<details>
<summary><strong>手動安裝</strong></summary>

1. 安裝 Git、ffmpeg 與 uv：

   ```bash
   sudo apt install git ffmpeg                       # Ubuntu；其他發行版請使用對應的套件管理工具
   curl -LsSf https://astral.sh/uv/install.sh | sh   # 安裝 uv
   ```

2. 開啟新的終端機，再執行：

   ```bash
   git clone https://github.com/xthywork/meeting-transcriber.git ~/meeting-transcriber
   uv tool install -e ~/meeting-transcriber --python 3.12
   ```

</details>

<details>
<summary><strong>檔案存放位置</strong></summary>

專案資料夾的結構：

```
meeting-transcriber/
├── README.md               使用說明
├── CHANGELOG.md            更新紀錄
├── LICENSE                 授權條款
├── pyproject.toml          套件設定與版本
├── .env.example            設定檔範例
├── .gitignore
├── install.sh              一鍵安裝
├── src/meeting_transcriber/
│   ├── __init__.py
│   ├── cli.py              指令與說明文字
│   ├── config.py           選項與環境變數
│   ├── audio.py            讀取錄音、依停頓切段
│   ├── transcriber.py      轉錄流程與自動重新轉錄
│   ├── specdecode.py       推測解碼（預設）
│   ├── graphdecode.py      逐字解碼（-d graph）
│   ├── kvcache.py          解碼用的記憶體配置
│   ├── memory.py           估算同時轉錄的段數
│   ├── speakers.py         以聲紋統一說話人編號
│   ├── weights.py          下載與檢查模型
│   ├── update.py           mtt --update
│   └── moss/               轉錄模型的程式碼
│       ├── __init__.py
│       ├── configuration.py
│       ├── modeling.py
│       └── processing.py
└── weights/                模型與快取（首次執行時自動建立）
```

| 內容 | 位置 |
|---|---|
| 程式碼 | 專案資料夾 |
| 模型、下載暫存檔、顯示卡驅動的編譯快取 | 專案資料夾內的 `weights/` |
| 設定檔 | 專案資料夾內的 `.env`（選用） |
| Python 與相關套件（約 7 GB） | 由 uv 管理，執行 `uv tool dir` 可查看位置 |
| 逐字稿 | 執行時指定的位置，預設為目前所在的資料夾 |

`mtt` 執行時只會寫入 `weights/` 與逐字稿，不會寫入系統的其他位置。

</details>

<details>
<summary><strong>搬移與移除</strong></summary>

- **搬移**：`mtt` 直接執行專案資料夾內的程式碼，安裝後請勿移動或重新命名專案資料夾。
  - 需要搬移時，搬移後在新位置重新執行 `uv tool install -e <專案資料夾> --python 3.12`。
- **移除**：執行 `uv tool uninstall meeting-transcriber`，再刪除專案資料夾。
  - uv 會保留下載過的套件以加快日後安裝；如需釋放空間，執行 `uv cache prune`。

</details>

---

## 使用方式

```
mtt [選項] 錄音檔 [輸出檔]
```

基本用法（不需任何設定）：

```bash
mtt 會議.m4a
```

- 完成後，**目前所在的工作目錄**會產生 `會議.md`，即為逐字稿。
- 錄音檔支援 mp3、m4a、wav、mp4 等 ffmpeg 可讀取的格式；可以寫檔名，也可以寫完整路徑。

### 輸出檔

輸出檔可寫相對路徑（`./`、`../`，相對於目前所在的工作目錄）或絕對路徑（`/`、`~/`）：

```bash
mtt 會議.m4a
mtt 會議.m4a ./週會.md
mtt 會議.m4a ./週會/
mtt 會議.m4a /data/紀錄/週會.md
```

- 指定資料夾時（已存在的資料夾，或以 `/` 結尾），檔名沿用錄音檔名。
- 輸出的資料夾必須已經存在。
- 輸出檔已存在時，會先詢問是否覆蓋（`[y/N]`）；輸入 `y` 才會覆蓋，直接按 Enter 則取消。
- 逐字稿一律以 UTF-8 編碼、LF 換行存檔。

### 輸出格式

- `meeting`（預設）每次換人換行，行首標註時間與說話人編號。
- `text` 每句一行，行首保留開始時間，如 `[00:14]` 或 `[1:02:03]`。
- `plain` 只留正文，段落間空一行。同一轉錄段內換人說話，或兩句間隔達 2 秒就換段。
  段落達 200 字後，從下一句另起一段。跨轉錄段時只看間隔和字數。
  合併兩句時，若前一句以半形英數字或 ASCII 標點結尾，且後一句以半形英數字、半形左括號或半形引號開頭，就補一個空格。
  接縫任一側是中日韓文字或全形標點時直接接上，不補標點。

`text` 與 `plain` 都略過聲紋對應，不標註說話人。三種格式沿用相同的檔名規則。

### 常用選項

若想固定設定可參考 .env 環境變數設定。

| 選項 | 說明 | 範例 |
|---|---|---|
| `-m` | 音檔切片每段長度 | `-m fast`、`-m 7` |
| `-p` | 同時轉錄的段數 | `-p 4` |
| `-r` | 顯示記憶體用量上限（GB） | `-r 10` |
| `-d` | 解碼方式：`spec`（預設）、`graph`（1.0.0 方式）、`hf`（最慢）；通常不需指定 | `-d graph` |
| `-f`、`--format` | 輸出格式：`meeting`（預設）、`text`、`plain` | `-f plain` |
| `-h` | 顯示簡短說明 | |
| `-help` | 顯示詳細說明 | |
| `-v` | 顯示版本 | |
| `--update` | 更新至最新版 | |

- 選項可放在錄音檔與輸出檔的前面、中間或後面。
- 顯示記憶體相關數值的 GB 均指 GiB（1 GiB = 1024³ bytes），與程式輸出一致。

範例：

```bash
mtt -m fast 會議.m4a                  # 速度優先
mtt -m high 會議.m4a                  # 說話人辨識準確度優先
mtt -m 7 -r 10 會議.m4a ./逐字稿.md    # 每段 7 分鐘，顯示記憶體上限 10 GB
mtt -m fast -p 4 會議.m4a ./紀錄/     # 每段 5 分鐘，同時轉錄 4 段，存到 ./紀錄/會議.md
mtt -f text 訪談.m4a                  # 每句一行，保留時間
mtt -f plain 演講.m4a ./演講.txt      # 只留正文，合併成段落
```

<details>
<summary><strong><code>-m</code> 速度與準確度</strong></summary>

`mtt` 會將錄音切成多段，再同時轉錄多段以加快速度。`-m` 設定每段的長度：

| 寫法 | 每段長度 | 特色 |
|---|---|---|
| `-m high` | 15 分鐘 | 說話人辨識最準確 |
| `-m mid` | 10 分鐘 | 速度與準確度折衷 |
| `-m fast` | 5 分鐘 | 速度最快 |
| `-m 7` | 自訂分鐘數 | 建議不超過 15 分鐘 |

每段長度的影響：

- **速度**：段越短，每段需要的顯示記憶體越少，可同時轉錄的段數越多，速度越快。
- **說話人辨識**：段越短，每段內各人說的話越少，聲紋越難比對，同一人越容易被分成多個編號。
- **文字內容**：不受影響，三種模式轉出的文字同樣完整；切點一律選在說話停頓處，句子不會被切斷。

兩小時會議的實測（同時轉錄的段數與所需時間）：

| `-m` | 每段長度 | RTX 3060 12 GB（加速前） | RTX 5070 Ti 16 GB | 說話人辨識 |
|---|---|---|---|---|
| `high` | 15 分鐘 | 3 段，約 11 分鐘 | 4 段，約 3.5 分鐘 | 最準確 |
| `mid` | 10 分鐘 | 4 段，約 8 分鐘 | 6 段，約 2.6 分鐘 | 偶有零星無法辨識發言人 |
| `fast` | 5 分鐘 | 8 段，約 5 分鐘 | 12 段，約 1.7 分鐘 | 會出現數個無法辨識發言人的對話 |

- **未指定 `-m`**：顯示記憶體剩餘 7 GB 以上時使用 `high`；不足 7 GB 時改用 `mid`，容納不下 `mid` 時用 `fast`。
- **以數字指定**：建議不超過 15 分鐘，更長的段落品質會下降。
  - 每段 20 分鐘時，同時轉錄的段數較少，總時間反而比 15 分鐘長（RTX 5070 Ti 實測約 4.3 分鐘，15 分鐘約 3.5 分鐘）。
  - 每段 30 分鐘時，模型會提早結束，遺漏段落結尾數分鐘的內容，且不會顯示提示。

</details>

<details>
<summary><strong><code>-r</code> 顯示記憶體</strong></summary>

`-r` 設定 `mtt` 最多使用多少顯示記憶體（GB），程式會依這個數值計算可以同時轉錄幾段。

- **未指定 `-r`**（建議）：以程式啟動時顯示卡的剩餘空間計算，其他程式已占用的部分不計入。
  程式開始時會顯示「以剩餘空間 X GB 估算」。
- **指定 `-r 10`**：最多使用 10 GB，並以 10 GB 計算段數。
  適合轉錄時還要執行其他使用顯示卡的程式（例如遊戲、其他 AI 工具），預留空間給它們。
- 指定的數值超過顯示卡總量時，以總量為準。
- 執行中若其他程式臨時占用，導致顯示記憶體不足，`mtt` 會自動將同時轉錄的段數減半並繼續執行。

</details>

<details>
<summary><strong><code>-p</code> 同時轉錄段數</strong></summary>

`-p` 設定一次同時轉錄幾段。段數越多速度越快，但需要的顯示記憶體也越多：
模型本身約 1.7 GB，每多轉錄一段，`high` 約多 2.9 GB、`mid` 約 2.0 GB、`fast` 約 1.1 GB。

- **未指定 `-p`**（建議）：自動使用顯示記憶體容納得下的最大段數。
- **指定 `-p 4`**：固定同時轉錄 4 段。
  - 有指定 `-m` 時：容納不下會顯示錯誤，並說明最多可以同時轉錄幾段。
  - 沒指定 `-m` 時：自動選擇可容納 4 段的最長段長，例如 `high` 放不下 4 段就改用 `mid`。

</details>

---

## 常見問題

<details>
<summary><strong>出現「顯示記憶體不足」時該怎麼做？</strong></summary>

訊息會說明目前的限制與建議的調整方式。可以：

- 關閉其他使用顯示卡的程式（遊戲、其他 AI 工具等）。
- 減少 `-p`。
- 以 `-m` 選擇較短的段長，例如 `-m fast`。

</details>

<details>
<summary><strong>逐字稿出現只有一兩句話的 Pxx？</strong></summary>

- 某人在某一段只說了很短的話時，聲紋不足以辨認，會被視為新的說話人。
- 改用 `-m high` 可以減少這種情況。

</details>

<details>
<summary><strong>出現「找不到 mtt」？</strong></summary>

執行 `uv tool update-shell`，關閉終端機後重新開啟。

</details>

<details>
<summary><strong>是否支援沒有 NVIDIA 顯示卡的電腦？</strong></summary>

目前僅支援配備 NVIDIA 顯示卡（RTX 30 系列以後）的 Linux 電腦。

</details>

---

## 設定檔

將 `.env.example` 複製為 `.env`，移除所需項目行首的 `#` 後修改，即可省去每次輸入選項：

```bash
# 每段長度：high（15 分）、mid（10 分）、fast（5 分），或分鐘數（建議不超過 15）。
# 未設定時依顯示記憶體自動選擇。
# MTT_MODE=mid

# 顯示記憶體用量上限（GB）。未設定時以程式啟動時顯示卡的剩餘空間估算。
# MTT_MAX_VRAM_GB=12

# 同時轉錄的段數。未設定時依顯示記憶體估算。
# MTT_PARALLEL=3

# 停頓的最短秒數。
# MTT_MIN_SILENCE=0.5

# 解碼方式：spec（推測解碼，預設）、graph（1.0.0 的逐字解碼）、hf（一般解碼，最慢）。
# MTT_DECODE=graph

# 輸出格式：meeting（時間與說話人，預設）、text（逐句標時間）、plain（分段正文）。
# MTT_FORMAT=plain
```

- `.env` 須放在專案資料夾內；在任何資料夾執行 `mtt` 都使用同一份設定。
- 同一項設定出現在多處時，優先順序如下：指令參數 → 環境變數 → 專案資料夾的 `.env` → 預設值。

---

## 授權

Copyright 2026 xthywork

`mtt` 以 [Apache License 2.0](LICENSE) 授權，條款詳見 LICENSE。

- `src/meeting_transcriber/moss/` 內的程式碼來自
  [OpenMOSS-Team/MOSS-Transcribe-Diarize](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize)（revision 10304d9），
  採 Apache License 2.0，各檔案開頭註明來源與修改情形。
- 執行時下載的轉錄模型（[MOSS-Transcribe-Diarize](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize)）
  與聲紋模型（[speechbrain/spkrec-ecapa-voxceleb](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb)）
  皆採 Apache License 2.0，不包含在本 repo 中。
