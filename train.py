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
from sklearn.preprocessing import StandardScaler, normalize

from config import (
    CLASSES,
    DATASET_DIR,
    DATASET_INFO_PATH,
    DATASET_TEST_DIR,
    DATASET_TRAIN_DIR,
    INFERENCE_MODEL_PATH,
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


def _metric_summary(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Menghitung akurasi (%) dan macro precision/recall/f1 pada data uji."""
    rep = classification_report(y_true, y_pred, labels=CLASSES, output_dict=True, zero_division=0)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)) * 100, 2),
        "precision": round(float(rep["macro avg"]["precision"]), 3),
        "recall": round(float(rep["macro avg"]["recall"]), 3),
        "f1": round(float(rep["macro avg"]["f1-score"]), 3),
    }


def _cosine_knn_predict(
    Z_train: np.ndarray,
    y_train: np.ndarray,
    Z_test: np.ndarray,
    k: int = 15,
    alpha: float = 0.5,
    batch_size: int = 512,
) -> np.ndarray:
    """Prediksi cosine k-NN berbobot jarak secara batch."""
    total = len(y_train)
    n_cls = len(CLASSES)
    cw = {
        cls: float((total / (n_cls * max(int(np.sum(y_train == cls)), 1))) ** alpha)
        for cls in CLASSES
    }
    preds: List[str] = []
    for start in range(0, len(Z_test), batch_size):
        sims = Z_test[start : start + batch_size] @ Z_train.T
        top_idx = np.argpartition(sims, -k, axis=1)[:, -k:]
        top_sims = np.take_along_axis(sims, top_idx, axis=1)
        weights = 1.0 / np.maximum(1.0 - top_sims, 1e-4)
        top_labels = y_train[top_idx]
        scores = np.vstack([(weights * (top_labels == cls)).sum(axis=1) * cw[cls] for cls in CLASSES]).T
        preds.extend([CLASSES[int(i)] for i in np.argmax(scores, axis=1)])
    return np.asarray(preds)


def _evaluate_comparisons(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    primary_model: PCAClassifier,
    primary_pred: np.ndarray,
    log: Callable[[str], None],
) -> List[Dict]:
    """Mengevaluasi beberapa konfigurasi HOG dan PCA pada data uji untuk tabel perbandingan."""
    log("Menghitung perbandingan lengkap konfigurasi model pada data uji...")
    results: List[Dict] = []

    # 1. Baseline k-NN tanpa PCA - hanya HOG Full 8x8 (900 fitur)
    sc_8 = StandardScaler()
    Z_tr_8 = normalize(sc_8.fit_transform(X_train[:, :900]).astype(np.float32), axis=1).astype(np.float32)
    Z_te_8 = normalize(sc_8.transform(X_test[:, :900]).astype(np.float32), axis=1).astype(np.float32)
    pred_8 = _cosine_knn_predict(Z_tr_8, y_train, Z_te_8)
    results.append({
        "id": "knn_hog_8x8",
        "model": "Cosine k-NN",
        "features": "HOG Full 8×8",
        "selection": "Tanpa PCA (Baseline)",
        "num_features": 900,
        "feature_scope": "hog_8x8",
        "is_primary": False,
        **_metric_summary(y_test, pred_8),
    })

    # 2. Baseline k-NN tanpa PCA - seluruh 3.348 fitur HOG
    X_tr_scaled = primary_model.scaler.transform(X_train).astype(np.float32)
    X_te_scaled = primary_model.scaler.transform(X_test).astype(np.float32)
    pred_full_hog = _cosine_knn_predict(
        normalize(X_tr_scaled, axis=1).astype(np.float32),
        y_train,
        normalize(X_te_scaled, axis=1).astype(np.float32),
    )
    results.append({
        "id": "knn_hog_all",
        "model": "Cosine k-NN",
        "features": "HOG Multi-Scale + Regional",
        "selection": "Tanpa PCA (Baseline)",
        "num_features": int(X_train.shape[1]),
        "feature_scope": "hog_all",
        "is_primary": False,
        **_metric_summary(y_test, pred_full_hog),
    })

    # 3. PCA Subspace Reconstruction per kelas (40 PC per kelas)
    sub_model = PCAClassifier(n_components=40, method="subspace").fit(X_train, y_train)
    pred_sub = sub_model.predict(X_test)
    results.append({
        "id": "pca_subspace",
        "model": "PCA Subspace",
        "features": "HOG Multi-Scale + Regional",
        "selection": "PCA per Kelas (40 PC)",
        "num_features": 40,
        "feature_scope": "pca_40",
        "is_primary": False,
        **_metric_summary(y_test, pred_sub),
    })

    # 4. PCA + Nearest Centroid (ruang PCA utama 245 fitur)
    cent_mat = np.vstack([primary_model.centroids_[c] for c in primary_model.classes_])
    Z_te_primary = primary_model.transform(X_test)
    pred_cent = np.asarray([primary_model.classes_[int(i)] for i in np.argmax(Z_te_primary @ cent_mat.T, axis=1)])
    results.append({
        "id": "pca_centroid",
        "model": "PCA + Nearest Centroid",
        "features": "HOG Multi-Scale + Regional",
        "selection": f"PCA ({primary_model.pca.n_components_} PC, skip {primary_model.skip_pcs_})",
        "num_features": int(primary_model.X_pca_train_.shape[1]),
        "feature_scope": "pca_active",
        "is_primary": False,
        **_metric_summary(y_test, pred_cent),
    })

    # 5. PCA + Cosine k-NN standar (200 PC tanpa skip & whitening)
    Z_tr_200 = normalize(primary_model.pca.transform(X_tr_scaled)[:, :200].astype(np.float32), axis=1).astype(np.float32)
    Z_te_200 = normalize(primary_model.pca.transform(X_te_scaled)[:, :200].astype(np.float32), axis=1).astype(np.float32)
    pred_200 = _cosine_knn_predict(Z_tr_200, y_train, Z_te_200)
    results.append({
        "id": "pca_200_knn",
        "model": "PCA + Cosine k-NN",
        "features": "HOG Multi-Scale + Regional",
        "selection": "PCA Standar (200 PC)",
        "num_features": 200,
        "feature_scope": "pca_200",
        "is_primary": False,
        **_metric_summary(y_test, pred_200),
    })

    # 6. Model Utama: PCA + Power-Whitened Cosine k-NN
    results.append({
        "id": "pca_whitened_knn",
        "model": "PCA + Power-Whitened k-NN",
        "features": "HOG Multi-Scale + Regional",
        "selection": f"PCA ({primary_model.pca.n_components_} PC, skip {primary_model.skip_pcs_}, wp={primary_model.whiten_power})",
        "num_features": int(primary_model.X_pca_train_.shape[1]),
        "feature_scope": "pca_active",
        "is_primary": True,
        **_metric_summary(y_test, primary_pred),
    })

    return results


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
    comparisons = _evaluate_comparisons(X_train, y_train, X_test, y_test, model, y_pred, log)

    log("Menyimpan model terlatih (.joblib & .npz ringan untuk web/Vercel)...")
    joblib.dump(model, MODEL_PATH, compress=3)
    model.save_npz(INFERENCE_MODEL_PATH)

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
        "pca_explained_variance_ratios": [
            round(float(v) * 100, 4) for v in model.pca.explained_variance_ratio_
        ],
        "comparisons": comparisons,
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
