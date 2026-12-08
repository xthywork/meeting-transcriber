# meeting-transcriber（mtr）

用 [MOSS-Audio](https://github.com/OpenMOSS/MOSS-Audio) 4B-Instruct 把長會議錄音轉成逐字稿，在單張 12 GB 顯卡（例如 RTX 3060）上就能跑。
輸出的逐字稿是給語言模型讀的，不做排版：每段一行，開頭標上這段的時間範圍。

```
[00:00–03:34] 嗯，对，就是那，那个东西还是要把它处理一下的。……

[03:34–07:14] ……
```

## 安裝

需要 NVIDIA 顯卡（約 11 GB 顯存）、ffmpeg、[uv](https://docs.astral.sh/uv/)。

```bash
git clone git@github.com:xthybot/meeting-transcriber.git ~/meeting-transcriber
uv tool install -e ~/meeting-transcriber
```

第一次執行時會從 Hugging Face 下載模型權重（約 10 GB）。權重放在：

1. 設定 `MTR_WEIGHTS_DIR` 指定的資料夾；
2. 沒指定、且用 `-e` 從專案資料夾安裝：專案裡的 `weights/`（不進 git）；
3. 其他情況：`~/.local/share/meeting-transcriber/`。

## 設定

每個設定都可以用指令參數、環境變數或 `.env`（把 `.env.example` 複製成 `.env`）指定。
優先順序：指令參數 > 環境變數 > 目前資料夾的 `.env` > 專案資料夾的 `.env` > 預設值。

| 指令參數 | 環境變數 | 預設 | 說明 |
|---|---|---|---|
| `--max-vram` | `MTR_MAX_VRAM_GB` | 整張顯卡 | 最多使用幾 GB 顯存 |
| `--segment-seconds` | `MTR_SEGMENT_SECONDS` | 依顯存推算 | 每段長度（秒） |
| `--segment-tolerance` | `MTR_SEGMENT_TOLERANCE` | 30 | 切點可前後移動幾秒，在範圍內挑停頓最久處切 |
| `--min-silence` | `MTR_MIN_SILENCE` | 0.5 | 停多久（秒）才算停頓 |
| `--weights-dir` | `MTR_WEIGHTS_DIR` | 見上方 | 模型權重資料夾 |

### 顯存推算

所有數字都從模型的 `config.json` 和權重檔讀出來（`src/meeting_transcriber/memory.py`）：

- **權重**：權重檔記錄的總大小，4B-Instruct 是 9.73 GiB。
- **每秒音訊多用的顯存**：輸入每秒 14 個 token（音訊 12.5 + 時間標記 1.5）；
  每個 token 的 KV cache 是 2 × 36 層 × 8 個 KV head × 128 維 × 2 bytes = 144 KiB；
  預填時每個 token 還有約 109 KiB 的中間張量（MLP、attention、RMSNorm）。合計每秒約 3.46 MiB。
- **保留**：CUDA context 與 cuBLAS 工作區（torch 算不到）約 0.3~0.4 GiB，另留 0.3 GiB 給記憶體碎片，共 0.6 GiB。

**峰值 ≈ 9.73 GiB + 秒數 × 3.46 MiB**。最長片段取下面兩者較小的：

- **顯存**：(可用顯存 − 0.6 − 9.73) ÷ 3.46 MiB
- **模型長度上限**：模型一次最多處理 `max_position_embeddings` = 40960 個 token（輸入 + 輸出），超過訓練範圍輸出會失真。
  每秒音訊最多用 22 個 token（輸入 14 + 輸出 8），只用到上限的 80%：40960 × 0.8 ÷ 22 ≈ **1489 秒**

沒指定每段長度時，以實測驗證過的 RTX 3060 12 GB 每段 240 秒為基準，顯存越多段落越長，但邊際效應遞減：
**最長片段每翻倍，預設長度只多 25%**，也就是

> 預設長度 = 240 × (最長片段 ÷ 385)^log2(1.25) 秒（385 秒是 3060 的最長片段）

且不超過「最長片段 − 移動範圍」，無條件捨去到 10 秒。

| 可用顯存 | 最長片段 | 預設每段 |
|---|---|---|
| 10.5 GiB | 51 秒 | 放不下，停止 |
| 11 GiB | 199 秒 | 160±30 秒 |
| 11.63 GiB（RTX 3060 12 GB） | 385 秒 | **240±30 秒**（基準） |
| 15.6 GiB（16 GB 顯卡）以上 | 1489 秒（模型長度上限） | 370±30 秒 |

實測對照（RTX 3060）：270 秒預估 10.64 / 實測 10.6 GiB；300 秒預估 10.74 / 實測 10.8 GiB；600 秒預估 11.76 GiB，實測顯存不足。

設定的長度加上移動範圍超過最長片段時，會自動縮短並提醒；顯卡被其他程式佔用時也會提醒。

### 卡住的判斷上限

每段最多輸出 **秒數 × 8** 個 token，超過就當成卡在重複迴圈：
華語說話一般每秒 4~6 字、很快約 7~8 字，取 8；模型的 tokenizer 每字（含標點）平均 0.71、最高 0.83 token，取 1。

## 使用

```bash
mtr 會議.m4a                                  # 輸出 會議_transcript.md（放在錄音檔旁邊）
mtr 會議.m4a -o 逐字稿.md
mtr --segment-seconds 240 --max-vram 11 會議.m4a
```

2 小時的會議約 20 分鐘轉完。跑完（或中途出錯、按 Ctrl+C）都會卸載模型、釋放顯存。

## 流程

1. **找停頓**：ffmpeg 量出平均音量，比平均小 2 dB 以下、持續 0.5 秒（可設定）以上的地方算停頓。
2. **切段**：從頭開始，每段在「長度 ± 移動範圍」之間挑停頓最久的地方切，不會切斷句子；長度預設依顯存推算。
3. **轉錄**：每段用官方提示詞「请转录这段音频。」，不取樣、不加重複懲罰（標點最多）。
4. **檢查與補救**：符合下面任一條就算失敗——
   - 輸出到上限（片段秒數 × 8 個 token）還沒停：卡在重複迴圈；
   - 同一個字或詞（1~4 字）連續重複 10 次以上。

   失敗時先改用 `repetition_penalty=1.05` 重跑同一段；還是失敗，從中間最安靜處切兩半各自重跑（最多切兩層）；都救不回來就保留結果並提醒人工檢查。
5. **輸出**：只留逐字稿一個檔案，不留暫存檔。

為了塞進 12 GB 顯卡做的調整：模型以 bf16 載入、attention 用 sdpa、預填時只算最後一個位置的 logits、音訊編碼器每批只處理 8 塊。

## 授權

`src/meeting_transcriber/moss/` 改寫自 [OpenMOSS/MOSS-Audio](https://github.com/OpenMOSS/MOSS-Audio)（commit 66326e6），以 Apache License 2.0 授權，全文見 `LICENSES/Apache-2.0.txt`；各檔開頭註明了修改內容。模型權重同樣以 Apache License 2.0 授權。
