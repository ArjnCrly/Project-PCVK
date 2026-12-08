"""Entry point utama untuk menjalankan website lokal Deteksi Ekspresi Wajah (HOG + PCA)."""

import threading
import webbrowser

from app import app
from config import MODEL_PATH, WEB_HOST, WEB_PORT
from download_dataset import download_fer2013_zip, extract_three_classes
from train import train_and_evaluate


def ensure_ready() -> None:
    """Memastikan dataset Kaggle dan model terlatih tersedia sebelum server dibuka."""
    if not MODEL_PATH.exists():
        print("Model terlatih belum ditemukan. Menyiapkan dataset Kaggle & melatih model...")
        zip_path = download_fer2013_zip()
        extract_three_classes(zip_path)
        train_and_evaluate()


def main() -> None:
    """Menjalankan server website lokal dan membuka browser secara otomatis."""
    ensure_ready()
    url = f"http://{WEB_HOST}:{WEB_PORT}"
    print(f"\n========================================================")
    print("  WEBSITE LOKAL DETEKSI EKSPRESI WAJAH (HOG + PCA)")
    print(f"  Buka di browser: {url}")
    print("  Tekan Ctrl+C untuk menghentikan server")
    print("========================================================\n")

    # Buka browser otomatis setelah server siap menerima koneksi
    threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    app.run(host=WEB_HOST, port=WEB_PORT, debug=False, threaded=True)


if __name__ == "__main__":
    main()
