"""Aplikasi web lokal (Flask) untuk deteksi & klasifikasi ekspresi wajah HOG + PCA."""

import base64
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_from_directory

from config import (
    BASE_DIR,
    CLASS_COLORS,
    CLASSES,
    DATASET_DIR,
    DATASET_INFO_PATH,
    DATASET_TRAIN_DIR,
    INFERENCE_MODEL_PATH,
    METRICS_PATH,
    MODEL_PATH,
    MODELS_DIR,
    STATIC_SAMPLES_DIR,
    WEB_HOST,
    WEB_PORT,
)
from features import (
    detect_faces,
    extract_hog_with_preview,
    get_hog_feature_breakdown,
    resize_for_inference,
)
from pca_classifier import PCAClassifier

IS_VERCEL = bool(os.environ.get("VERCEL") or os.environ.get("VERCEL_ENV"))

app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "templates"),
    static_folder=str(BASE_DIR / "public" / "static"),
    static_url_path="/static",
)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # Maksimal upload 16 MB
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0


@app.after_request
def add_no_cache_headers(response):
    """Mencegah cache browser agar pembaruan UI lokal langsung aktif saat refresh."""
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    return response

_model_lock = threading.RLock()
_model: Optional[PCAClassifier] = None

_train_lock = threading.Lock()
_training_state: Dict[str, Any] = {
    "status": "idle",  # idle | running | done | error
    "logs": [],
    "error": None,
}

ALLOWED_PLOTS = {
    "confusion_matrix.png",
    "pca_projection_2d.png",
    "pca_explained_variance.png",
}


def _load_model_from_disk() -> Optional[PCAClassifier]:
    """Memuat model inferensi ringan NPZ (prioritas) atau fallback ke joblib lokal."""
    if INFERENCE_MODEL_PATH.exists():
        return PCAClassifier.load_npz(INFERENCE_MODEL_PATH)
    if MODEL_PATH.exists():
        import joblib

        return joblib.load(MODEL_PATH)
    return None


def get_model() -> Optional[PCAClassifier]:
    """Memuat model PCA secara lazy dan thread-safe."""
    global _model
    with _model_lock:
        if _model is None:
            _model = _load_model_from_disk()
        return _model


def reload_model() -> Optional[PCAClassifier]:
    """Memuat ulang model dari disk setelah proses training selesai."""
    global _model
    with _model_lock:
        _model = _load_model_from_disk()
        return _model


def _read_json_safe(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _encode_png_b64(img: np.ndarray, upscale_to: int = 0) -> str:
    """Mengubah array citra OpenCV menjadi data URL PNG base64."""
    out = img
    if upscale_to > 0 and (img.shape[0] != upscale_to or img.shape[1] != upscale_to):
        out = cv2.resize(img, (upscale_to, upscale_to), interpolation=cv2.INTER_NEAREST)
    ok, buf = cv2.imencode(".png", out)
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _decode_b64_image(data_url: str) -> Optional[np.ndarray]:
    """Mendekode data URL base64 dari browser canvas menjadi frame BGR."""
    if not data_url:
        return None
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    try:
        raw = base64.b64decode(data_url)
    except Exception:
        return None
    arr = np.frombuffer(raw, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _predict_faces_on_image(
    frame: np.ndarray,
    model: PCAClassifier,
    include_hog_vis: bool = True,
    cropped_face: bool = False,
    all_face_previews: bool = False,
) -> Dict[str, Any]:
    """Menjalankan deteksi wajah + ekstraksi HOG + klasifikasi PCA pada sebuah gambar."""
    t0 = time.perf_counter()
    if not cropped_face:
        frame = resize_for_inference(frame, max_side=960)
    h_img, w_img = frame.shape[:2]

    if cropped_face:
        boxes = [(0, 0, w_img, h_img)]
    else:
        boxes = detect_faces(frame)[:5]

    results: List[Dict[str, Any]] = []
    for idx, (x, y, w, h) in enumerate(boxes):
        roi = frame[y : y + h, x : x + w]
        if roi.size == 0:
            continue

        want_vis = include_hog_vis and (all_face_previews or idx == 0)
        features, processed, hog_vis = extract_hog_with_preview(roi, include_hog_vis=want_vis)
        with _model_lock:
            label, confidence, score_map, pca_2d = model.predict_one_detailed(features)

        item: Dict[str, Any] = {
            "face_index": idx + 1,
            "box": [int(x), int(y), int(w), int(h)],
            "label": label,
            "confidence": round(float(confidence) * 100, 1),
            "scores": {cls: round(float(score_map.get(cls, 0.0)) * 100, 1) for cls in CLASSES},
            "pca_2d": [round(pca_2d[0], 3), round(pca_2d[1], 3)],
        }
        if want_vis:
            item["preprocessed_b64"] = _encode_png_b64(processed, upscale_to=144)
            if hog_vis is not None:
                item["hog_vis_b64"] = _encode_png_b64(hog_vis, upscale_to=144)
            roi_square = cv2.resize(roi, (144, 144), interpolation=cv2.INTER_AREA)
            item["roi_b64"] = _encode_png_b64(roi_square)
        results.append(item)

    inference_ms = round((time.perf_counter() - t0) * 1000, 2)
    return {
        "frame": frame,
        "faces": results,
        "frame_w": int(w_img),
        "frame_h": int(h_img),
        "inference_ms": inference_ms,
    }


def _annotate_image(frame: np.ndarray, faces: List[Dict[str, Any]]) -> str:
    """Menggambar bounding box dan label prediksi pada gambar hasil dan mengembalikan base64 PNG."""
    annotated = frame.copy()
    scale_factor = 1.0
    if max(annotated.shape[:2]) < 240:
        scale_factor = 240.0 / max(annotated.shape[:2])
        annotated = cv2.resize(
            annotated,
            (int(annotated.shape[1] * scale_factor), int(annotated.shape[0] * scale_factor)),
            interpolation=cv2.INTER_CUBIC,
        )

    multi = len(faces) > 1
    for face in faces:
        x, y, w, h = [int(v * scale_factor) for v in face["box"]]
        label = face["label"]
        conf = face["confidence"]
        color = CLASS_COLORS.get(label, (255, 255, 255))
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)

        prefix = f"#{face['face_index']} " if multi else ""
        text = f"{prefix}{label.upper()} ({conf:.1f}%)"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
        ly = max(y - 6, th + 10)
        cv2.rectangle(annotated, (x, ly - th - 8), (x + tw + 10, ly + 4), color, -1)
        cv2.putText(
            annotated,
            text,
            (x + 5, ly - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            2,
        )

    return _encode_png_b64(annotated)


@app.route("/")
@app.route("/index.html")
def index():
    """Halaman utama web lokal."""
    return render_template("index.html")


@app.route("/api/status")
def api_status():
    """Mengembalikan status model, dataset, dan metrik evaluasi."""
    model = get_model()
    metrics = _read_json_safe(METRICS_PATH)
    dataset_info = _read_json_safe(DATASET_INFO_PATH)
    available_plots = {
        name: (MODELS_DIR / name).exists() for name in sorted(ALLOWED_PLOTS)
    }
    with _train_lock:
        train_state = {
            "status": _training_state["status"],
            "logs": list(_training_state["logs"][-25:]),
            "error": _training_state["error"],
        }

    hog_info = get_hog_feature_breakdown()
    feature_info: Dict[str, Any] = {
        "hog": hog_info,
        "pca": None,
    }
    if model is not None and model.X_pca_train_ is not None:
        total_pcs = int(
            getattr(model, "n_pca_components_", 0)
            or (model.pca.n_components_ if model.pca is not None else 0)
        )
        var_ratios_arr = getattr(model, "pca_explained_variance_ratio_", None)
        if var_ratios_arr is None and model.pca is not None:
            var_ratios_arr = model.pca.explained_variance_ratio_

        active_pcs = int(model.X_pca_train_.shape[1])
        hog_total = max(int(hog_info["total"]), 1)
        feature_info["pca"] = {
            "total_components": total_pcs,
            "skip_top_pcs": int(model.skip_pcs_),
            "active_features": active_pcs,
            "whiten_power": float(model.whiten_power),
            "n_neighbors": int(model.n_neighbors),
            "metric": model.metric,
            "class_balance_alpha": float(model.class_balance_alpha),
            "train_vectors": int(model.X_pca_train_.shape[0]),
            "reduction_pct": round((1.0 - active_pcs / hog_total) * 100, 2),
            "variance_ratios": (
                [round(float(v) * 100, 4) for v in var_ratios_arr]
                if var_ratios_arr is not None
                else []
            ),
        }

    return jsonify(
        {
            "model_loaded": model is not None,
            "can_train": not IS_VERCEL,
            "is_vercel": IS_VERCEL,
            "classes": CLASSES,
            "metrics": metrics,
            "dataset_info": dataset_info,
            "feature_info": feature_info,
            "plots": available_plots,
            "training": train_state,
        }
    )


def _resolve_sample_file(subpath: str) -> Optional[Path]:
    """Mencari file sampel secara aman dari folder dataset lokal atau static/samples."""
    if not subpath:
        return None
    if subpath.startswith("samples/"):
        rel = subpath[len("samples/") :]
        target = (STATIC_SAMPLES_DIR / rel).resolve()
        if STATIC_SAMPLES_DIR.resolve() in target.parents and target.is_file():
            return target
        return None
    target = (DATASET_DIR / subpath).resolve()
    if DATASET_DIR.resolve() in target.parents and target.is_file():
        return target
    return None


@app.route("/api/dataset_samples")
def api_dataset_samples():
    """Mengembalikan daftar sampel gambar dari dataset Kaggle atau static/samples."""
    samples: Dict[str, List[Dict[str, str]]] = {cls: [] for cls in CLASSES}
    has_full_dataset = DATASET_TRAIN_DIR.exists() and any(
        (DATASET_TRAIN_DIR / cls).exists() and any((DATASET_TRAIN_DIR / cls).iterdir())
        for cls in CLASSES
    )

    if has_full_dataset:
        root = DATASET_TRAIN_DIR
        rel_prefix = "train"
    elif STATIC_SAMPLES_DIR.exists():
        root = STATIC_SAMPLES_DIR
        rel_prefix = "samples"
    else:
        root = DATASET_DIR
        rel_prefix = ""

    for cls in CLASSES:
        cls_dir = root / cls
        if not cls_dir.exists():
            continue
        files = [
            p
            for p in sorted(cls_dir.iterdir())
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        ]
        step = max(1, len(files) // 6)
        picked = files[::step][:6]
        for p in picked:
            rel = f"{rel_prefix}/{cls}/{p.name}" if rel_prefix else f"{cls}/{p.name}"
            samples[cls].append(
                {
                    "name": p.name,
                    "class": cls,
                    "rel_path": rel,
                    "url": f"/dataset-sample/{rel}",
                }
            )
    return jsonify({"samples": samples})


@app.route("/dataset-sample/<path:subpath>")
def serve_dataset_sample(subpath: str):
    """Menyajikan file gambar sampel secara aman dari dataset lokal atau static/samples."""
    target = _resolve_sample_file(subpath)
    if target is None:
        return jsonify({"error": "File tidak ditemukan"}), 404
    return send_from_directory(str(target.parent), target.name)


@app.route("/models/<filename>")
def serve_model_plot(filename: str):
    """Menyajikan grafik evaluasi PNG dari folder models."""
    if filename not in ALLOWED_PLOTS:
        return jsonify({"error": "Grafik tidak tersedia"}), 404
    target = MODELS_DIR / filename
    if not target.exists():
        return jsonify({"error": "File grafik belum dibuat"}), 404
    return send_from_directory(str(MODELS_DIR), filename)


@app.route("/api/predict_frame", methods=["POST"])
def api_predict_frame():
    """Endpoint klasifikasi real-time opsional untuk stream kamera laptop."""
    model = get_model()
    if model is None:
        return (
            jsonify(
                {
                    "error": "Model belum dilatih. Klik 'Latih Ulang Model' di tab Evaluasi atau jalankan train.py."
                }
            ),
            400,
        )

    payload = request.get_json(silent=True) or {}
    frame = _decode_b64_image(payload.get("image", ""))
    if frame is None:
        return jsonify({"error": "Frame gambar tidak valid"}), 400

    include_hog_vis = bool(payload.get("include_hog_vis", True))
    res = _predict_faces_on_image(
        frame, model, include_hog_vis=include_hog_vis, cropped_face=False
    )
    res.pop("frame", None)
    return jsonify(res)


@app.route("/api/predict_image", methods=["POST"])
@app.route("/api/predict_upload", methods=["POST"])
def api_predict_image():
    """Endpoint utama: menerima foto input dari kamera (base64), galeri (file), atau sampel Kaggle."""
    model = get_model()
    if model is None:
        return jsonify({"error": "Model belum dilatih."}), 400

    cropped_face = False
    frame: Optional[np.ndarray] = None
    source_type = "gallery"

    if "image" in request.files:
        file = request.files["image"]
        data = np.frombuffer(file.read(), dtype=np.uint8)
        frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
        cropped_face = request.form.get("cropped_face", "false").lower() == "true"
        source_type = request.form.get("source", "gallery")
    else:
        payload = request.get_json(silent=True) or {}
        if payload.get("image"):
            frame = _decode_b64_image(payload["image"])
            cropped_face = bool(payload.get("cropped_face", False))
            source_type = payload.get("source", "camera")
        elif payload.get("sample_path"):
            target = _resolve_sample_file(payload["sample_path"])
            if target is not None:
                frame = cv2.imread(str(target), cv2.IMREAD_COLOR)
                cropped_face = bool(payload.get("cropped_face", True))
                source_type = "sample"

    if frame is None:
        return jsonify({"error": "Gambar tidak ditemukan atau format tidak didukung."}), 400

    res = _predict_faces_on_image(
        frame,
        model,
        include_hog_vis=True,
        cropped_face=cropped_face,
        all_face_previews=True,
    )
    processed_frame = res.pop("frame")
    res["annotated_b64"] = _annotate_image(processed_frame, res["faces"])
    res["source"] = source_type
    return jsonify(res)


def _run_training_job() -> None:
    """Menjalankan training di thread terpisah agar web tetap responsif."""
    def append_log(msg: str) -> None:
        with _train_lock:
            _training_state["logs"].append(msg)

    try:
        from train import train_and_evaluate

        train_and_evaluate(progress_callback=append_log)
        reload_model()
        with _train_lock:
            _training_state["status"] = "done"
            _training_state["error"] = None
    except Exception as exc:
        with _train_lock:
            _training_state["status"] = "error"
            _training_state["error"] = str(exc)


@app.route("/api/train", methods=["POST"])
def api_train():
    """Memulai proses pelatihan ulang model HOG + PCA di latar belakang."""
    if IS_VERCEL:
        return (
            jsonify(
                {
                    "error": "Pelatihan ulang tidak didukung di Vercel Serverless. Jalankan train.py secara lokal lalu push model."
                }
            ),
            400,
        )
    with _train_lock:
        if _training_state["status"] == "running":
            return jsonify({"message": "Pelatihan model sedang berlangsung."}), 409
        _training_state["status"] = "running"
        _training_state["logs"] = ["Memulai pelatihan model HOG + PCA..."]
        _training_state["error"] = None

    thread = threading.Thread(target=_run_training_job, daemon=True)
    thread.start()
    return jsonify({"message": "Pelatihan model dimulai."})


@app.route("/api/train_status")
def api_train_status():
    """Memeriksa progres pelatihan model."""
    with _train_lock:
        state = {
            "status": _training_state["status"],
            "logs": list(_training_state["logs"][-25:]),
            "error": _training_state["error"],
        }
    metrics = _read_json_safe(METRICS_PATH) if state["status"] == "done" else None
    return jsonify({"training": state, "metrics": metrics})


if __name__ == "__main__":
    print(f"\nServer web lokal berjalan di: http://{WEB_HOST}:{WEB_PORT}")
    print("Tekan Ctrl+C untuk menghentikan server.\n")
    app.run(host=WEB_HOST, port=WEB_PORT, debug=False, threaded=True)
