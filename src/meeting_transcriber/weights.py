"""找模型權重；沒有就從 Hugging Face 下載（固定版本，與驗證時相同）。"""
import json
from pathlib import Path

ASR_REPO = "OpenMOSS-Team/MOSS-Transcribe-Diarize"
ASR_REVISION = "10304d926740cf5a5cee05a268086e3265197910"   # 與 moss/ 內的模型程式碼同一版
SPEAKER_REPO = "speechbrain/spkrec-ecapa-voxceleb"
SPEAKER_REVISION = "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286"
_ASR_FILES = ["config.json", "generation_config.json", "model.safetensors.index.json", "processor_config.json",
              "preprocessor_config.json", "tokenizer_config.json", "tokenizer.json", "chat_template.jinja"]
_SPEAKER_FILES = ["hyperparams.yaml", "embedding_model.ckpt", "mean_var_norm_emb.ckpt", "classifier.ckpt",
                  "label_encoder.txt"]


def _asr_complete(d: Path) -> bool:
    if not all((d / f).exists() for f in _ASR_FILES):
        return False
    shards = set(json.loads((d / "model.safetensors.index.json").read_text())["weight_map"].values())
    return all((d / s).exists() for s in shards)


def ensure_weights(weights_dir: Path, log=print) -> tuple[Path, Path]:
    """回傳 (轉錄模型資料夾, 聲紋模型資料夾)。"""
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import enable_progress_bars

    enable_progress_bars()          # 只有第一次下載會用到；中斷後重跑會從斷掉的地方接著下載
    asr = weights_dir / ASR_REPO.split("/")[-1]
    if not _asr_complete(asr):
        log(f"第一次使用，下載轉錄模型（約 1.8 GB）到 {asr}")
        snapshot_download(ASR_REPO, revision=ASR_REVISION, local_dir=asr)
    speaker = weights_dir / SPEAKER_REPO.split("/")[-1]
    if not all((speaker / f).exists() for f in _SPEAKER_FILES):
        log(f"下載聲紋模型（約 80 MB）到 {speaker}")
        snapshot_download(SPEAKER_REPO, revision=SPEAKER_REVISION, local_dir=speaker)
    return asr, speaker
