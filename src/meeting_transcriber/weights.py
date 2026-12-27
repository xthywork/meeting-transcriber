"""尋找模型權重；不存在時從 Hugging Face 下載固定版本。之後切換為離線模式，轉錄過程不再連網。"""
import json
import os
from pathlib import Path

ASR_REPO = "OpenMOSS-Team/MOSS-Transcribe-Diarize"
ASR_REVISION = "10304d926740cf5a5cee05a268086e3265197910"   # 與 moss/ 內的模型程式碼同一版
SPEAKER_REPO = "speechbrain/spkrec-ecapa-voxceleb"
SPEAKER_REVISION = "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286"
_ASR_FILES = ["config.json", "generation_config.json", "model.safetensors.index.json", "processor_config.json",
              "preprocessor_config.json", "tokenizer_config.json", "tokenizer.json", "chat_template.jinja"]
_ASR_PATTERNS = _ASR_FILES + ["*.safetensors", "vocab.json", "merges.txt", "added_tokens.json",
                              "special_tokens_map.json"]
_SPEAKER_FILES = ["hyperparams.yaml", "embedding_model.ckpt", "mean_var_norm_emb.ckpt", "classifier.ckpt",
                  "label_encoder.txt"]


def _asr_complete(d: Path) -> bool:
    if not all((d / f).exists() for f in _ASR_FILES):
        return False
    try:
        shards = set(json.loads((d / "model.safetensors.index.json").read_text())["weight_map"].values())
    except (ValueError, KeyError):           # 索引檔損毀時重新下載
        return False
    return all((d / s).exists() for s in shards)


def ensure_weights(weights_dir: Path, log=print, *, need_speaker: bool = True) -> tuple[Path, Path]:
    """回傳 (轉錄模型資料夾, 聲紋模型資料夾)，只檢查與下載需要的模型。"""
    from huggingface_hub import constants, snapshot_download
    from huggingface_hub.utils import disable_progress_bars
    from transformers.utils.logging import disable_progress_bar

    asr = weights_dir / ASR_REPO.split("/")[-1]
    speaker = weights_dir / SPEAKER_REPO.split("/")[-1]
    downloads = []
    if not _asr_complete(asr):
        downloads.append((f"首次使用，下載轉錄模型（約 1.8 GB）至 {asr}", ASR_REPO, ASR_REVISION, asr, _ASR_PATTERNS))
    if need_speaker and not all((speaker / f).exists() for f in _SPEAKER_FILES):
        downloads.append((f"下載聲紋模型（約 80 MB）至 {speaker}", SPEAKER_REPO, SPEAKER_REVISION, speaker,
                          _SPEAKER_FILES))
    for message, repo, revision, target, patterns in downloads:
        log(message)
        try:
            snapshot_download(repo, revision=revision, local_dir=target, allow_patterns=patterns)
        except Exception as e:
            raise SystemExit(f"模型下載失敗（{type(e).__name__}）：請檢查網路連線後重新執行，下載會從中斷處繼續") from e
    stale = speaker / "label_encoder.ckpt"     # 0.2.0 由 speechbrain 建立、指向系統快取的捷徑
    if need_speaker and stale.is_symlink():
        stale.unlink()
    os.environ["HF_HUB_OFFLINE"] = "1"         # 模型已全部在本機
    constants.HF_HUB_OFFLINE = True            # 已載入的 huggingface_hub 也立即生效
    disable_progress_bars()         # 下載時顯示進度；之後載入模型不顯示
    disable_progress_bar()
    return asr, speaker
