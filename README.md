# Sistem Deteksi & Klasifikasi Ekspresi Wajah (HOG + PCA) — Web Lokal

Proyek Akhir PCVK (Pengolahan Citra dan Visi Komputer) — Kelompok 2.

Aplikasi website lokal berbasis **Flask** yang menerima **input foto wajah** dari **kamera laptop** maupun **galeri/file**, lalu menghasilkan **deteksi wajah dan klasifikasi ekspresi** ke dalam 3 kelas (**netral**, **senang**, **sedih**) menggunakan ekstraksi fitur **HOG (Histogram of Oriented Gradients)** dan klasifikasi **PCA (Principal Component Analysis)** dengan dataset publik dari **Kaggle (`msambare/fer2013`)**.

## Struktur Proyek

```text
Proyek Akhir kel 2/
├── app.py                # Server web lokal Flask & REST API prediksi/pelatihan
├── main.py               # Entry point (cek model, jalankan server, buka browser)
├── config.py             # Konfigurasi kelas, parameter HOG, PCA, dataset, & port web
├── features.py           # Deteksi wajah (Haar Cascade), penyelarasan ROI, resize, & HOG
├── pca_classifier.py     # Klasifikasi subspace PCA (StandardScaler + PCA + cosine k-NN/centroid)
├── download_dataset.py   # Pengunduh & ekstraktor dataset Kaggle FER-2013 (3 kelas)
├── train.py              # Pelatihan, evaluasi akurasi, confusion matrix, & grafik PCA
├── detect_realtime.py    # (Opsional) Mode deteksi desktop OpenCV
├── templates/index.html  # Antarmuka website lokal (Input Kamera / Galeri -> Output)
├── static/style.css      # Styling halaman web
├── static/app.js         # Logika upload galeri, jepret kamera laptop, & visualisasi
├── dataset/              # Dataset FER-2013 Kaggle (train/ & test/ untuk netral, senang, sedih)
└── models/               # Model terlatih (.joblib), metrik (.json), & grafik evaluasi (.png)
```

## Alur Metode

1. **Input Foto Wajah**: Pengguna memilih foto dari **Galeri / File** di perangkat atau menjepret foto langsung menggunakan **Kamera Laptop** (juga tersedia mode deteksi *live* opsional).
2. **Deteksi Wajah**: Menggunakan OpenCV Haar Cascade (`haarcascade_frontalface_default.xml`) untuk menemukan lokasi wajah pada foto (atau dapat dilewati jika foto sudah berupa *crop* wajah).
3. **Preprocessing**: Konversi grayscale dan resize ke `48×48` agar selaras dengan citra FER-2013 tanpa distorsi kontras berlebih.
4. **Ekstraksi Fitur (HOG)**: Multi-scale + Regional HOG (`cell=(8,8)`, `(6,6)`, serta area khusus mulut dan alis/mata) menghasilkan vektor **3.348 fitur** beserta citra visualisasi gradien HOG.
5. **Klasifikasi (PCA)**: Standardisasi `StandardScaler`, proyeksi ke **250 komponen utama PCA**, penghapusan 5 komponen pencahayaan awal (`skip_top_pcs=5`) + *eigenvalue power-whitening* (`0.4`), dan klasifikasi *distance-weighted cosine k-NN* di subspace PCA.

## Cara Menjalankan Website Lokal

Buka PowerShell di folder proyek:

```powershell
cd "D:\Arjuna\Kuliah\PCVK\Proyek Akhir kel 2"
.\.venv\Scripts\python.exe main.py
```

Atau jalankan server web langsung:

```powershell
.\.venv\Scripts\python.exe app.py
```

Kemudian buka browser (Chrome / Edge) dan akses:

```text
http://127.0.0.1:5000
```

### Fitur Website
- **Tab Input Foto (Kamera / Galeri)**:
  - **Dari Galeri / File**: Unggah foto wajah (JPG/PNG/BMP), lihat pratinjau, lalu klik **Deteksi & Klasifikasi Ekspresi**.
  - **Ambil dari Kamera Laptop**: Buka kamera laptop lalu klik **Jepret Foto & Klasifikasi** (tersedia juga opsi *Mode Deteksi Live Otomatis*).
  - **Output Lengkap**: Foto beranotasi (*bounding box* & label kelas), skor probabilitas `Netral` / `Senang` / `Sedih`, pemilih multi-wajah jika ada >1 wajah, koordinat PCA `(PC1, PC2)`, serta pratinjau tahapan `1. Crop Wajah → 2. Grayscale (48×48) → 3. Fitur HOG`.
- **Tab Dataset & Evaluasi Model**:
  - Menampilkan sumber dataset Kaggle (`msambare/fer2013`), jumlah data latih & uji, Precision/Recall/F1 per kelas, Confusion Matrix, plot sebaran 2D PCA, kurva Explained Variance, dan tombol **Latih Ulang Model**.
