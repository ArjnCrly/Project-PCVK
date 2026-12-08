"""Script deteksi dan klasifikasi ekspresi wajah real-time via OpenCV (opsional/desktop).

Untuk tampilan website lokal, jalankan 'python app.py' atau 'python main.py'.
"""

from collections import deque
from typing import Dict

import cv2
import joblib
import numpy as np

from config import (
    CAMERA_INDEX,
    CLASS_COLORS,
    CLASSES,
    MODEL_PATH,
    SMOOTHING_WINDOW,
)
from features import detect_faces, extract_hog_features, load_face_detector
from pca_classifier import PCAClassifier


def draw_hud(
    frame: np.ndarray,
    scores: Dict[str, float] | None,
    show_hog: bool,
    hog_vis: np.ndarray | None,
) -> None:
    """Menggambar panel skor probabilitas dan (opsional) visualisasi HOG."""
    panel_w = 240
    panel_h = 125
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), (25, 25, 25), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    cv2.putText(
        frame,
        "Skor Ekspresi (HOG+PCA)",
        (20, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
    )

    for idx, cls in enumerate(CLASSES):
        y_pos = 58 + idx * 24
        score = scores.get(cls, 0.0) if scores else 0.0
        bar_len = int(score * 120)
        color = CLASS_COLORS[cls]

        cv2.putText(
            frame,
            f"{cls.capitalize():<7}",
            (20, y_pos),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (230, 230, 230),
            1,
        )
        cv2.rectangle(frame, (88, y_pos - 11), (208, y_pos + 2), (70, 70, 70), -1)
        cv2.rectangle(frame, (88, y_pos - 11), (88 + bar_len, y_pos + 2), color, -1)
        cv2.putText(
            frame,
            f"{score * 100:4.0f}%",
            (212, y_pos),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (220, 220, 220),
            1,
        )

    h, w = frame.shape[:2]
    cv2.putText(
        frame,
        "[H] Toggle Visualisasi HOG   |   [Q / ESC] Keluar",
        (12, h - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (220, 240, 255),
        1,
    )

    if show_hog and hog_vis is not None:
        hog_big = cv2.resize(hog_vis, (140, 140), interpolation=cv2.INTER_NEAREST)
        hog_bgr = cv2.cvtColor(hog_big, cv2.COLOR_GRAY2BGR)
        x_start = w - 150
        y_start = 10
        frame[y_start : y_start + 140, x_start : x_start + 140] = hog_bgr
        cv2.rectangle(
            frame, (x_start, y_start), (x_start + 140, y_start + 140), (255, 255, 255), 1
        )


def run_realtime_detection() -> None:
    """Menjalankan deteksi ekspresi wajah real-time via jendela OpenCV."""
    if not MODEL_PATH.exists():
        print(
            f"[ERROR] File model tidak ditemukan di: {MODEL_PATH}\n"
            "Jalankan 'python download_dataset.py' lalu 'python train.py' terlebih dahulu."
        )
        return

    model: PCAClassifier = joblib.load(MODEL_PATH)
    detector = load_face_detector()

    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(
            "Tidak dapat membuka kamera laptop. Pastikan kamera tidak sedang digunakan aplikasi lain."
        )

    score_history: deque[Dict[str, float]] = deque(maxlen=SMOOTHING_WINDOW)
    show_hog = False

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            faces = detect_faces(frame, detector)
            primary_scores: Dict[str, float] | None = None
            primary_hog_vis: np.ndarray | None = None

            if not faces:
                score_history.clear()

            for idx, (x, y, w, h) in enumerate(faces):
                face_roi = frame[y : y + h, x : x + w]
                if show_hog and idx == 0:
                    features, hog_vis = extract_hog_features(face_roi, visualize=True)
                    primary_hog_vis = hog_vis
                else:
                    features = extract_hog_features(face_roi, visualize=False)

                label, confidence, score_map = model.predict_one(features)
                if idx == 0:
                    score_history.append(score_map)
                    avg_scores = {
                        cls: float(np.mean([s.get(cls, 0.0) for s in score_history]))
                        for cls in CLASSES
                    }
                    label = max(avg_scores, key=avg_scores.get)
                    confidence = avg_scores[label]
                    primary_scores = avg_scores

                color = CLASS_COLORS.get(label, (255, 255, 255))
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                text = f"{label.upper()} ({confidence * 100:.1f}%)"
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                label_y = max(y - 10, th + 10)
                cv2.rectangle(
                    frame,
                    (x, label_y - th - 8),
                    (x + tw + 10, label_y + 4),
                    color,
                    -1,
                )
                cv2.putText(
                    frame,
                    text,
                    (x + 5, label_y - 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                )

            draw_hud(frame, primary_scores, show_hog, primary_hog_vis)
            cv2.imshow("Deteksi Ekspresi Wajah - HOG + PCA", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("h"), ord("H")):
                show_hog = not show_hog
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_realtime_detection()
