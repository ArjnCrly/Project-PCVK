"""Script untuk mengunduh dan menyiapkan dataset ekspresi wajah dari Kaggle (FER-2013).

Sumber dataset:
  Kaggle - msambare/fer2013 (https://www.kaggle.com/datasets/msambare/fer2013)

Dataset asli memiliki 7 kelas, lalu difilter dan dipetakan menjadi 3 kelas:
  - neutral -> netral
  - happy   -> senang
  - sad     -> sedih
"""

import io
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict

from config import BASE_DIR, DATASET_DIR

KAGGLE_FER2013_URL = "https://www.kaggle.com/api/v1/datasets/download/msambare/fer2013"

# Pemetaan nama folder Kaggle -> nama kelas sistem
LABEL_MAPPING: Dict[str, str] = {
    "neutral": "netral",
    "happy": "senang",
    "sad": "sedih",
}

ARCHIVE_PATH = BASE_DIR / "downloads" / "fer2013.zip"
DATASET_META_PATH = DATASET_DIR / "dataset_info.json"


def download_fer2013_zip(dest_path: Path = ARCHIVE_PATH, force: bool = False) -> Path:
    """Mengunduh arsip ZIP FER-2013 dari Kaggle."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 10_000_000 and not force:
        print(f"File arsip sudah ada: {dest_path}")
        return dest_path

    print(f"Mengunduh dataset FER-2013 dari Kaggle...\nURL: {KAGGLE_FER2013_URL}")
    req = urllib.request.Request(
        KAGGLE_FER2013_URL,
        headers={"User-Agent": "Mozilla/5.0 (PCVK-Project)"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        total_size = int(resp.headers.get("Content-Length", 0))
        downloaded = 0
        chunk_size = 1024 * 256
        with open(dest_path, "wb") as f:
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                if total_size > 0:
                    pct = downloaded / total_size * 100
                    print(f"\rProgres unduhan: {downloaded / (1024*1024):.1f} MB / {total_size / (1024*1024):.1f} MB ({pct:.1f}%)", end="", flush=True)
    print("\nUnduhan selesai.")
    return dest_path


def extract_three_classes(zip_path: Path = ARCHIVE_PATH, clean_existing: bool = True) -> dict:
    """Mengekstrak hanya 3 kelas (netral, senang, sedih) dari arsip FER-2013."""
    if clean_existing and DATASET_DIR.exists():
        shutil.rmtree(DATASET_DIR)

    for split in ("train", "test"):
        for cls in LABEL_MAPPING.values():
            (DATASET_DIR / split / cls).mkdir(parents=True, exist_ok=True)

    counts = {
        "train": {cls: 0 for cls in LABEL_MAPPING.values()},
        "test": {cls: 0 for cls in LABEL_MAPPING.values()},
    }

    print("Mengekstrak gambar untuk kelas: netral, senang, sedih...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            parts = Path(member.filename).parts
            # Format standar msambare/fer2013: train/<emotion>/<file>.jpg atau test/<emotion>/<file>.jpg
            if len(parts) < 3:
                continue
            split_name = parts[-3].lower()
            emotion_name = parts[-2].lower()
            filename = parts[-1]

            if split_name not in ("train", "test"):
                continue
            if emotion_name not in LABEL_MAPPING:
                continue

            target_cls = LABEL_MAPPING[emotion_name]
            out_file = DATASET_DIR / split_name / target_cls / filename
            with zf.open(member, "r") as src, open(out_file, "wb") as dst:
                shutil.copyfileobj(src, dst)
            counts[split_name][target_cls] += 1

    info = {
        "source": "Kaggle - msambare/fer2013",
        "url": "https://www.kaggle.com/datasets/msambare/fer2013",
        "classes": list(LABEL_MAPPING.values()),
        "mapping": LABEL_MAPPING,
        "counts": counts,
        "total_train": sum(counts["train"].values()),
        "total_test": sum(counts["test"].values()),
    }
    DATASET_META_PATH.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def main() -> None:
    zip_path = download_fer2013_zip()
    info = extract_three_classes(zip_path)
    print("\n=== DATASET BERHASIL DISIAPKAN ===")
    print(f"Sumber      : {info['source']} ({info['url']})")
    print(f"Total Train : {info['total_train']} gambar -> {info['counts']['train']}")
    print(f"Total Test  : {info['total_test']} gambar -> {info['counts']['test']}")


if __name__ == "__main__":
    main()
