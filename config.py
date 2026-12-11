"""Konfigurasi terpusat untuk sistem deteksi dan klasifikasi ekspresi wajah HOG + PCA."""

from pathlib import Path

# Direktori proyek
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
DATASET_TRAIN_DIR = DATASET_DIR / "train"
DATASET_TEST_DIR = DATASET_DIR / "test"
DATASET_INFO_PATH = DATASET_DIR / "dataset_info.json"

MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "hog_pca_expression_model.joblib"
INFERENCE_MODEL_PATH = MODELS_DIR / "hog_pca_inference.npz"
METRICS_PATH = MODELS_DIR / "training_metrics.json"
STATIC_SAMPLES_DIR = BASE_DIR / "public" / "static" / "samples"

# Daftar 3 kelas ekspresi wajah
CLASSES = ["netral", "senang", "sedih"]

# Warna bounding box (format BGR untuk OpenCV)
CLASS_COLORS = {
    "netral": (235, 175, 45),   # Biru muda / Cyan
    "senang": (60, 200, 90),    # Hijau
    "sedih": (247, 85, 168),    # Ungu
}

# Ukuran citra wajah untuk ekstraksi fitur (sesuai resolusi FER-2013)
IMAGE_SIZE = (48, 48)

# Parameter multi-scale + regional HOG (OpenCV HOGDescriptor -> total 3.348 fitur)
HOG_SCALES = [
    {"cell_size": (8, 8), "block_size": (16, 16), "block_stride": (8, 8)},
    {"cell_size": (6, 6), "block_size": (12, 12), "block_stride": (6, 6)},
]
HOG_REGION_WEIGHTS = {
    "mouth": 1.4,
    "brow": 1.4,
}

# Parameter visualisasi HOG (OpenCV + NumPy)
HOG_VIS_PARAMS = {
    "orientations": 9,
    "pixels_per_cell": (6, 6),
}

# Parameter klasifikasi PCA (lighting-invariant power-whitened subspace)
PCA_PARAMS = {
    "n_components": 250,
    "skip_top_pcs": 5,
    "whiten_power": 0.4,
    "method": "knn",
    "n_neighbors": 15,
    "metric": "cosine",
    "class_balance_alpha": 0.5,
}

# Parameter deteksi wajah Haar Cascade + pemangkasan margin agar sejajar dengan FER-2013
FACE_DETECTION_PARAMS = {
    "scaleFactor": 1.1,
    "minNeighbors": 5,
    "minSize": (48, 48),
}
HAAR_CROP_TRIM = {
    "top": 0.12,
    "bottom": 0.02,
    "side": 0.10,
}

# Parameter kamera dan server web lokal
CAMERA_INDEX = 0
SMOOTHING_WINDOW = 5
WEB_HOST = "127.0.0.1"
WEB_PORT = 5000
