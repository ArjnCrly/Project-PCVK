"""Script pelatihan dan evaluasi model ekspresi wajah berbasis HOG + PCA."""

import json
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import joblib
import matplotlib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from config import (
    CLASSES,
    DATASET_DIR,
    DATASET_INFO_PATH,
    DATASET_TEST_DIR,
    DATASET_TRAIN_DIR,
    METRICS_PATH,
    MODEL_PATH,
    MODELS_DIR,
    PCA_PARAMS,
)
from features import extract_hog_features
from pca_classifier import PCAClassifier

# Gunakan backend non-interaktif agar aman dijalankan dari server web / CLI
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def load_images_from_dir(base_dir: Path) -> Tuple[List[np.ndarray], List[str]]:
    """Memuat citra wajah grayscale beserta label dari folder berstruktur <base_dir>/<kelas>."""
    images: List[np.ndarray] = []
    labels: List[str] = []

    for cls in CLASSES:
        cls_dir = base_dir / cls
        if not cls_dir.exists():
            continue
        for img_path in sorted(cls_dir.iterdir()):
            if img_path.is_file() and img_path.suffix.lower() in VALID_EXTS:
                img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    images.append(img)
                    labels.append(cls)
    return images, labels


def build_features(
    images: List[np.ndarray], labels: List[str], augment_flip: bool = False
) -> Tuple[np.ndarray, np.ndarray]:
    """Mengekstrak fitur multi-scale HOG dari daftar citra."""
    X_list: List[np.ndarray] = []
    y_list: List[str] = []

    for img, label in zip(images, labels):
        X_list.append(extract_hog_features(img, visualize=False))
        y_list.append(label)

        if augment_flip:
            flipped = cv2.flip(img, 1)
            X_list.append(extract_hog_features(flipped, visualize=False))
            y_list.append(label)

    return np.asarray(X_list, dtype=np.float32), np.asarray(y_list)


def save_confusion_matrix_plot(
    y_true: np.ndarray, y_pred: np.ndarray, out_path: Path
) -> np.ndarray:
    """Menyimpan grafik Confusion Matrix sebagai PNG dan mengembalikan matriksnya."""
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(CLASSES)),
        yticks=np.arange(len(CLASSES)),
        xticklabels=[c.capitalize() for c in CLASSES],
        yticklabels=[c.capitalize() for c in CLASSES],
        title="Confusion Matrix - HOG + PCA (FER-2013)",
        ylabel="Label Sebenarnya",
        xlabel="Label Prediksi",
    )

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=12,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return cm


def save_pca_plots(model: PCAClassifier, out_dir: Path) -> None:
    """Menyimpan visualisasi 2D proyeksi PCA dan kurva cumulative explained variance."""
    if model.pca is None or model.X_pca_train_ is None or model.y_train_ is None:
        return

    # 1. Plot sebaran 2D PC1 vs PC2 (sampling maksimal 1.500 titik agar plot tetap rapi & cepat)
    if model.X_pca_train_.shape[1] >= 2:
        rng = np.random.default_rng(42)
        fig, ax = plt.subplots(figsize=(7, 5))
        plot_colors = {"netral": "#2d9cdb", "senang": "#27ae60", "sedih": "#9b51e0"}
        for cls in CLASSES:
            idx = np.where(model.y_train_ == cls)[0]
            if len(idx) > 500:
                idx = rng.choice(idx, size=500, replace=False)
            if len(idx) > 0:
                ax.scatter(
                    model.X_pca_train_[idx, 0],
                    model.X_pca_train_[idx, 1],
                    label=cls.capitalize(),
                    alpha=0.55,
                    s=18,
                    color=plot_colors.get(cls, None),
                    edgecolors="none",
                )
        var_pc1 = model.pca.explained_variance_ratio_[0] * 100
        var_pc2 = model.pca.explained_variance_ratio_[1] * 100
        ax.set_xlabel(f"PC1 ({var_pc1:.2f}% variansi)")
        ax.set_ylabel(f"PC2 ({var_pc2:.2f}% variansi)")
        ax.set_title("Sebaran Fitur HOG pada Ruang PCA (2D)")
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.35)
        fig.tight_layout()
        fig.savefig(out_dir / "pca_projection_2d.png", dpi=150)
        plt.close(fig)

    # 2. Plot Cumulative Explained Variance
    cum_var = np.cumsum(model.pca.explained_variance_ratio_) * 100
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(range(1, len(cum_var) + 1), cum_var, color="#4f46e5", linewidth=2)
    ax.fill_between(range(1, len(cum_var) + 1), cum_var, alpha=0.12, color="#4f46e5")
    ax.set_xlabel("Jumlah Komponen Utama (PCA)")
    ax.set_ylabel("Kumulatif Variansi Dijelaskan (%)")
    ax.set_title(f"Kurva Explained Variance PCA ({len(cum_var)} Komponen = {cum_var[-1]:.1f}%)")
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_dir / "pca_explained_variance.png", dpi=150)
    plt.close(fig)


def train_and_evaluate(
    progress_callback: Optional[Callable[[str], None]] = None,
) -> Dict:
    """Menjalankan pipeline pelatihan & evaluasi HOG + PCA dan menyimpan artefak."""
    def log(msg: str) -> None:
        print(msg, flush=True)
        if progress_callback:
            progress_callback(msg)

    t_start = time.time()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Gunakan split train/test bawaan Kaggle jika ada, atau fallback 80/20
    if DATASET_TRAIN_DIR.exists() and DATASET_TEST_DIR.exists():
        log("Memuat dataset train & test dari folder dataset Kaggle...")
        imgs_train, y_train_raw = load_images_from_dir(DATASET_TRAIN_DIR)
        imgs_test, y_test_raw = load_images_from_dir(DATASET_TEST_DIR)
        split_mode = "Kaggle Train/Test Split (msambare/fer2013)"
    else:
        log("Memuat dataset dari folder kelas...")
        all_imgs, all_labels = load_images_from_dir(DATASET_DIR)
        if len(all_imgs) < 15:
            raise RuntimeError(
                "Dataset belum tersedia. Jalankan 'python download_dataset.py' terlebih dahulu."
            )
        imgs_train, imgs_test, y_train_raw, y_test_raw = train_test_split(
            all_imgs, all_labels, test_size=0.2, random_state=42, stratify=all_labels
        )
        split_mode = "80/20 Stratified Split"

    train_counts = {cls: y_train_raw.count(cls) for cls in CLASSES}
    test_counts = {cls: y_test_raw.count(cls) for cls in CLASSES}
    log(f"Data latih: {len(imgs_train)} gambar {train_counts}")
    log(f"Data uji  : {len(imgs_test)} gambar {test_counts}")

    log("Mengekstrak fitur multi-scale HOG untuk data latih (dengan flip horizontal)...")
    X_train, y_train = build_features(imgs_train, y_train_raw, augment_flip=True)

    log("Mengekstrak fitur multi-scale HOG untuk data uji...")
    X_test, y_test = build_features(imgs_test, y_test_raw, augment_flip=False)

    log(f"Dimensi vektor HOG: {X_train.shape[1]} fitur. Melatih model PCA...")
    model = PCAClassifier(
        n_components=PCA_PARAMS["n_components"],
        method=PCA_PARAMS["method"],
        n_neighbors=PCA_PARAMS["n_neighbors"],
        metric=PCA_PARAMS["metric"],
        class_balance_alpha=PCA_PARAMS["class_balance_alpha"],
        skip_top_pcs=PCA_PARAMS["skip_top_pcs"],
        whiten_power=PCA_PARAMS["whiten_power"],
    )
    model.fit(X_train, y_train)

    log("Mengevaluasi akurasi model pada data uji...")
    y_pred = model.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    report_dict = classification_report(
        y_test, y_pred, labels=CLASSES, output_dict=True, zero_division=0
    )
    report_text = classification_report(
        y_test, y_pred, labels=CLASSES, zero_division=0, digits=3
    )

    log(f"Akurasi Uji: {acc * 100:.2f}%\n{report_text}")

    cm = save_confusion_matrix_plot(y_test, y_pred, MODELS_DIR / "confusion_matrix.png")
    save_pca_plots(model, MODELS_DIR)

    log("Menyimpan model terlatih...")
    joblib.dump(model, MODEL_PATH, compress=3)

    explained_var = float(np.sum(model.pca.explained_variance_ratio_) * 100)
    dataset_source = "Kaggle - msambare/fer2013"
    if DATASET_INFO_PATH.exists():
        try:
            ds_info = json.loads(DATASET_INFO_PATH.read_text(encoding="utf-8"))
            dataset_source = ds_info.get("source", dataset_source)
        except Exception:
            pass

    elapsed = round(time.time() - t_start, 2)
    metrics = {
        "accuracy": round(acc * 100, 2),
        "macro_f1": round(float(report_dict["macro avg"]["f1-score"]) * 100, 2),
        "weighted_f1": round(float(report_dict["weighted avg"]["f1-score"]) * 100, 2),
        "per_class": {
            cls: {
                "precision": round(float(report_dict[cls]["precision"]) * 100, 2),
                "recall": round(float(report_dict[cls]["recall"]) * 100, 2),
                "f1": round(float(report_dict[cls]["f1-score"]) * 100, 2),
                "support": int(report_dict[cls]["support"]),
            }
            for cls in CLASSES
        },
        "confusion_matrix": cm.tolist(),
        "classes": CLASSES,
        "hog_dimensions": int(X_train.shape[1]),
        "pca_components": int(model.pca.n_components_),
        "pca_explained_variance_pct": round(explained_var, 2),
        "pca_method": (
            f"{PCA_PARAMS['method']} ({PCA_PARAMS['metric']}, k={PCA_PARAMS['n_neighbors']}, "
            f"skip={PCA_PARAMS['skip_top_pcs']}, wp={PCA_PARAMS['whiten_power']})"
        ),
        "train_samples": int(len(imgs_train)),
        "train_samples_augmented": int(len(X_train)),
        "test_samples": int(len(imgs_test)),
        "train_counts": train_counts,
        "test_counts": test_counts,
        "dataset_source": dataset_source,
        "split_mode": split_mode,
        "training_time_sec": elapsed,
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    log(f"Selesai dalam {elapsed} detik! Model disimpan di: {MODEL_PATH}")
    return metrics


if __name__ == "__main__":
    train_and_evaluate()
