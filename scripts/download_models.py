"""Download the local models used by the All in RAG main chapters."""

import argparse
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
HUB = MODELS / "huggingface" / "hub"
os.environ["HF_HOME"] = str(HUB.parent)
os.environ["HF_HUB_CACHE"] = str(HUB)

from huggingface_hub import hf_hub_download, snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError

MODEL_FILES = ("*.json", "vocab.txt", "README.md", "LICENSE")
MODELS_BY_ID = {
    "BAAI/bge-small-zh-v1.5": (*MODEL_FILES, "model.safetensors"),
    "BAAI/bge-small-en": (*MODEL_FILES, "model.safetensors"),
    "BAAI/bge-base-en-v1.5": (*MODEL_FILES, "model.safetensors"),
    "BAAI/bge-large-zh-v1.5": (*MODEL_FILES, "pytorch_model.bin"),
    "BAAI/bge-m3": (*MODEL_FILES, "pytorch_model.bin", "sentencepiece.bpe.model",
                    "colbert_linear.pt", "sparse_linear.pt"),
    "bert-base-uncased": (*MODEL_FILES, "model.safetensors"),
    "google/siglip-base-patch16-256-multilingual": (*MODEL_FILES, "model.safetensors", "spiece.model"),
    "unstructuredio/yolo_x_layout": ("*.json", "yolox_l0.05.onnx"),
}


def main():
    from concurrent.futures import ThreadPoolExecutor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-proxy", action="store_true", help="Use the current proxy settings.")
    args = parser.parse_args()
    if not args.allow_proxy:
        os.environ["NO_PROXY"] = "*"

    default_hf_home = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "huggingface"
    user_hub = default_hf_home / "hub"
    for model_id in MODELS_BY_ID:
        folder = f"models--{model_id.replace('/', '--')}"
        source = user_hub / folder
        if (source / "refs" / "main").is_file() and not (HUB / folder).exists():
            shutil.copytree(source, HUB / folder)

    def download(item):
        model_id, patterns = item
        print(f"Preparing {model_id}", flush=True)
        try:
            cached = Path(snapshot_download(model_id, local_files_only=True))
            required = [name for name in patterns if name not in MODEL_FILES and "*" not in name]
            if all((cached / name).is_file() for name in required):
                print(f"Ready {model_id}: {cached}", flush=True)
                return
        except LocalEntryNotFoundError:
            pass
        path = snapshot_download(model_id, allow_patterns=patterns, max_workers=3)
        print(f"Ready {model_id}: {path}", flush=True)

    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs = [pool.submit(download, item) for item in MODELS_BY_ID.items()]
        if not (MODELS / "bge" / "Visualized_base_en_v1.5.pth").is_file():
            jobs.append(pool.submit(
                hf_hub_download,
                "BAAI/bge-visualized",
                "Visualized_base_en_v1.5.pth",
                local_dir=MODELS / "bge",
            ))
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
