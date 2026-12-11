# Sistem Deteksi & Klasifikasi Ekspresi Wajah (HOG + PCA)

Proyek Akhir PCVK (Pengolahan Citra dan Visi Komputer) — Kelompok 2.

Aplikasi website berbasis **Flask** yang menerima **input foto wajah** dari **kamera laptop** maupun **galeri/file**, lalu menghasilkan **deteksi wajah dan klasifikasi ekspresi** ke dalam 3 kelas (**netral**, **senang**, **sedih**) menggunakan ekstraksi fitur **HOG (Histogram of Oriented Gradients)** dan klasifikasi **PCA (Principal Component Analysis)** dengan dataset publik dari **Kaggle (`msambare/fer2013`)**.

## Struktur Proyek

```text
Proyek Akhir kel 2/
├── api/index.py          # Entry point WSGI untuk Vercel Serverless
├── vercel.json           # Konfigurasi routing Vercel
├── .vercelignore         # Mengecualikan dataset/training dari bundle Vercel
├── app.py                # Server Flask & REST API prediksi/evaluasi
├── main.py               # Entry point lokal (cek model, jalankan server, buka browser)
├── config.py             # Konfigurasi kelas, parameter HOG, PCA, dataset, & port web
├── features.py           # Deteksi wajah (Haar Cascade), penyelarasan ROI, resize, & HOG
├── pca_classifier.py     # Klasifikasi subspace PCA (inferensi NumPy murni via .npz)
├── download_dataset.py   # Pengunduh & ekstraktor dataset Kaggle FER-2013 (3 kelas)
├── train.py              # Pelatihan, evaluasi akurasi, perbandingan model, & grafik PCA
├── templates/index.html  # Antarmuka website (Input Kamera / Galeri -> Output)
├── static/               # CSS, JS, dan 18 sampel cepat (static/samples/)
├── dataset/              # Dataset FER-2013 Kaggle (lokal)
└── models/               # Model terlatih (.npz & .joblib), metrik (.json), & grafik (.png)
```

## Alur Metode

1. **Input Foto Wajah**: Pengguna memilih foto dari **Galeri / File** (otomatis di-resize di browser agar ringan & aman untuk batas 4,5 MB Vercel) atau menjepret foto langsung menggunakan **Kamera Laptop**.
2. **Deteksi Wajah**: OpenCV Haar Cascade (`haarcascade_frontalface_default.xml`) dengan penyelarasan ROI (`HAAR_CROP_TRIM`).
3. **Preprocessing**: Konversi grayscale dan resize ke `48×48` piksel.
4. **Ekstraksi Fitur (HOG)**: Multi-scale + Regional HOG (`full 8×8` = 900, `full 6×6` = 1.764, `mulut` = 324, `alis` = 360) menghasilkan vektor **3.348 fitur**.
5. **Klasifikasi (PCA)**: Standardisasi `StandardScaler`, proyeksi ke **250 komponen utama PCA** (`81,82%` variansi), penghapusan 5 PC pencahayaan awal (`skip_top_pcs=5` → **245 fitur PCA aktif**), *eigenvalue power-whitening* ($\lambda^{-0.4}$), dan *distance-weighted Cosine k-NN* (`k=15`).

## Menjalankan Secara Lokal

Untuk instalasi lengkap (termasuk fitur pelatihan ulang `train.py`):

```powershell
cd "D:\Arjuna\Kuliah\PCVK\Proyek Akhir kel 2"
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe main.py
```

Lalu buka **`http://127.0.0.1:5000`**.

## Deploy ke Vercel

1. Pastikan seluruh perubahan sudah di-push ke repository GitHub (`ArjnCrly/Project-PCVK`).
2. Buka [Vercel Dashboard](https://vercel.com/) → **Add New... > Project** → Import repository **`Project-PCVK`**.
3. Vercel otomatis membaca `vercel.json`, `api/index.py`, dan `requirements.txt` (`flask`, `numpy`, `opencv-python-headless`) serta mengabaikan file training berat melalui `.vercelignore`.
4. Klik **Deploy**. *(Catatan: pelatihan ulang model tetap dijalankan secara lokal karena Vercel bersifat serverless read-only.)*
