"""Script pengambilan dataset ekspresi wajah dari kamera laptop.

Kontrol keyboard saat jendela kamera terbuka:
  [1] Pilih kelas 'netral'
  [2] Pilih kelas 'senang'
  [3] Pilih kelas 'sedih'
  [SPASI] Ambil 1 foto wajah
  [A]     Aktifkan / matikan auto-capture (ambil otomatis setiap 0.3 detik)
  [Q/ESC] Keluar
"""

import time
from pathlib import Path

import cv2

from config import CAMERA_INDEX, CLASS_COLORS, CLASSES, DATASET_DIR
from features import detect_faces, load_face_detector


def ensure_dataset_dirs() -> None:
    """Membuat folder dataset untuk masing-masing kelas jika belum ada."""
    for cls in CLASSES:
        (DATASET_DIR / cls).mkdir(parents=True, exist_ok=True)


def count_images() -> dict[str, int]:
    """Menghitung jumlah gambar yang tersimpan di tiap folder kelas."""
    counts = {}
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    for cls in CLASSES:
        folder = DATASET_DIR / cls
        counts[cls] = sum(
            1 for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts
        )
    return counts


def open_camera(index: int = CAMERA_INDEX) -> cv2.VideoCapture:
    """Membuka kamera laptop (menggunakan DirectShow di Windows jika tersedia)."""
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(
            "Tidak dapat membuka kamera laptop. Pastikan kamera tidak sedang dipakai aplikasi lain."
        )
    return cap


def save_face_crop(face_roi, class_name: str) -> Path:
    """Menyimpan potongan gambar wajah ke folder kelas terkait."""
    timestamp = int(time.time() * 1000)
    out_path = DATASET_DIR / class_name / f"{class_name}_{timestamp}.jpg"
    cv2.imwrite(str(out_path), face_roi)
    return out_path


def run_collection() -> None:
    """Menjalankan antarmuka pengambilan dataset berbasis webcam."""
    ensure_dataset_dirs()
    detector = load_face_detector()
    cap = open_camera()

    active_class = CLASSES[0]
    auto_capture = False
    last_capture_time = 0.0
    capture_interval = 0.3  # detik

    print("\n=== PENGAMBILAN DATASET EKSPRESI WAJAH ===")
    print("Kontrol:")
    print("  [1] netral | [2] senang | [3] sedih")
    print("  [SPASI] Ambil 1 foto | [A] Toggle auto-capture | [Q/ESC] Keluar\n")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Gagal membaca frame dari kamera.")
                break

            frame = cv2.flip(frame, 1)
            display = frame.copy()
            faces = detect_faces(frame, detector)
            counts = count_images()

            primary_face_roi = None
            color = CLASS_COLORS[active_class]

            for idx, (x, y, w, h) in enumerate(faces):
                box_color = color if idx == 0 else (180, 180, 180)
                cv2.rectangle(display, (x, y), (x + w, y + h), box_color, 2)
                if idx == 0:
                    primary_face_roi = frame[y : y + h, x : x + w]

            # Auto-capture jika aktif dan wajah terdeteksi
            now = time.time()
            if auto_capture and primary_face_roi is not None:
                if now - last_capture_time >= capture_interval:
                    save_face_crop(primary_face_roi, active_class)
                    last_capture_time = now
                    counts[active_class] += 1

            # Panel informasi di bagian atas
            cv2.rectangle(display, (0, 0), (display.shape[1], 105), (25, 25, 25), -1)
            mode_text = "AUTO-CAPTURE: ON" if auto_capture else "AUTO-CAPTURE: OFF"
            mode_color = (0, 220, 100) if auto_capture else (180, 180, 180)

            cv2.putText(
                display,
                f"Kelas Aktif: {active_class.upper()}   |   {mode_text}",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color if not auto_capture else mode_color,
                2,
            )
            counts_str = "   ".join([f"{c}: {counts[c]}" for c in CLASSES])
            cv2.putText(
                display,
                f"Jumlah Data -> {counts_str}",
                (12, 58),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (230, 230, 230),
                1,
            )
            cv2.putText(
                display,
                "[1] Netral  [2] Senang  [3] Sedih  [SPASI] Foto  [A] Auto  [Q] Keluar",
                (12, 88),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (180, 220, 255),
                1,
            )

            cv2.imshow("Pengambilan Dataset - HOG + PCA", display)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                break
            elif key == ord("1"):
                active_class = "netral"
            elif key == ord("2"):
                active_class = "senang"
            elif key == ord("3"):
                active_class = "sedih"
            elif key in (ord("a"), ord("A")):
                auto_capture = not auto_capture
            elif key == 32:  # Spasi
                if primary_face_roi is not None:
                    save_face_crop(primary_face_roi, active_class)
                    print(f"Tersimpan 1 gambar untuk kelas '{active_class}'.")
                else:
                    print("Wajah tidak terdeteksi, posisikan wajah menghadap kamera.")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        final_counts = count_images()
        print("\nRingkasan dataset tersimpan:")
        for cls, total in final_counts.items():
            print(f"  - {cls}: {total} gambar")


if __name__ == "__main__":
    run_collection()
