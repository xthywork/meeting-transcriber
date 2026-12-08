"""找模型權重；沒有就從 Hugging Face 下載。"""
import json
from pathlib import Path

REPO_ID = "OpenMOSS-Team/MOSS-Audio-4B-Instruct"
_REQUIRED = ["config.json", "generation_config.json", "model.safetensors.index.json",
             "tokenizer_config.json", "vocab.json", "merges.txt"]


def _complete(model_dir: Path) -> bool:
    if not all((model_dir / f).exists() for f in _REQUIRED):
        return False
    shards = set(json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"].values())
    return all((model_dir / s).exists() for s in shards)


def ensure_weights(weights_dir: Path, log=print) -> Path:
    model_dir = weights_dir / REPO_ID.split("/")[-1]
    if not _complete(model_dir):
        from huggingface_hub import snapshot_download
        log(f"第一次使用：下載模型權重（約 10 GB）到 {model_dir}")
        snapshot_download(REPO_ID, local_dir=model_dir)
    return model_dir
