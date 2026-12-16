# Agri Chili — Deteksi Penyakit Daun Tanaman Cabai untuk Subak di Bali (PDTT Kasus 5)

Proyek ini dibuat untuk memenuhi tugas proyek kelompok mata kuliah **Pengolahan Data Tidak Terstruktur (PDTT)** Semester Ganjil 2026/2027 di **ITB STIKOM Bali**. Aplikasi **Agri Chili** membantu kelompok tani dan pengurus Subak di Bali mengenali penyakit daun cabai dari foto, melihat perkiraan luas area daun yang bergejala, dan memantau sebaran kasus per wilayah lewat dashboard.

- **Kasus:** Kasus 5 — Deteksi Penyakit Daun Tanaman Cabai untuk Kelompok Tani / Subak di Bali
- **Mata Kuliah:** Pengolahan Data Tidak Terstruktur (PDTT), Semester Ganjil 2026/2027
- **Kampus:** Institut Teknologi dan Bisnis (ITB) STIKOM Bali
- **Dosen Pengampu:** Ir. Putu Adi Guna Permana, S.Kom., M.Kom., IPM, ASEAN Eng.
- **Kelompok:** Kelompok 8

## Alur Kerja Sistem

Sistem berjalan mengikuti alur pengolahan data citra dari awal sampai dashboard:

`Unggah Foto Daun Cabai -> Validasi & Preprocessing -> Segmentasi HSV & Ekstraksi Fitur (RGB/HSV+GLCM & HOG+Warna) -> Prediksi CNN MobileNetV2 / SVM -> Simpan ke MongoDB (2 Koleksi + Aggregation Pipeline) -> REST API FastAPI -> Tampilan Web & Dashboard Streamlit`

Seluruh data riwayat pemeriksaan yang dipakai untuk simulasi di basis data bersifat dummy dan anonim. Sistem tidak menyimpan nama petani asli, NIK, nomor telepon, maupun data pribadi lainnya.

## Struktur Proyek

```text
cabe/
├── .env.example                # Contoh pengaturan MONGO_URI, ALLOWED_ORIGINS, dan API_BASE_URL
├── .gitignore                  # Mengecualikan .env, venv/, api_server.log, serta file *.keras & *.pkl
├── .streamlit/
│   └── config.toml             # Pengaturan tema warna dan font antarmuka Agri Chili
├── PDTT_Kasus5_Cabai.ipynb     # Notebook Google Colab (Cell 1 s.d. Cell 7, termasuk Cell 4B & 6B)
├── database.py                 # Koneksi MongoDB (pdtt_cabai_db), 2 koleksi, seeder 60 data, & pipeline agregasi
├── api.py                      # Backend REST API FastAPI (5 endpoint, validasi, CORS, log rotasi)
├── app.py                      # Frontend web deteksi dan dashboard pemantauan Agri Chili (Streamlit)
├── tests/
│   └── test_api.py             # Pengujian otomatis endpoint API, ekstraksi fitur, dan segmentasi HSV (pytest)
├── requirements.txt            # Daftar pustaka Python yang dibutuhkan
├── readme.md                   # Dokumentasi proyek, cara pasang, daftar API, pemeliharaan, & pembagian tugas
│
├── # File artefak model hasil ekspor Cell 7 Colab (diabaikan git, salin ke folder ini saat menjalankan API):
├── model_cnn_cabai.keras
├── model_svm_cabai.pkl
├── scaler_svm.pkl
└── class_names.json
```

## Dataset dan Lisensi

- **Nama Dataset:** Chili Plant Disease Dataset (`ahmadalmahsiri/chili-plant-disease` di Kaggle)
- **Tautan:** `https://www.kaggle.com/datasets/ahmadalmahsiri/chili-plant-disease`
- **Jumlah Data:** 500 citra mentah (485 citra unik setelah deduplikasi otomatis lintas folder *train/val/test*, melebihi batas minimal 300 citra)
- **Daftar 5 Kelas Kanonik:**
  1. `Chili___Healthy` — Daun Sehat (Healthy)
  2. `Chili___Leaf_curl` — Keriting Daun (Leaf Curl)
  3. `Chili___Leaf_spot` — Bercak Daun (Leaf Spot)
  4. `Chili___Whitefly` — Hama Kutu Kebul (Whitefly)
  5. `Chili___Yellowish` — Daun Menguning (Yellowish)
- **Keterangan Lisensi:** Pada halaman Kaggle sumber, pembuat dataset tidak mencantumkan label lisensi terbuka secara tertulis. Dataset diunduh melalui `kagglehub` dan hanya dipakai untuk keperluan belajar, praktikum, dan tugas kuliah dengan tetap mencantumkan sumber pembuatnya.

## Cara Instalasi dan Menjalankan Proyek

### 1. Latih Model dan Unduh Artefak di Google Colab
1. Unggah lalu buka `PDTT_Kasus5_Cabai.ipynb` di Google Colab.
2. Ubah runtime ke GPU T4 melalui menu *Runtime -> Change runtime type*.
3. Jalankan semua sel berurutan mulai dari **Cell 1 sampai Cell 7**.
4. Setelah **Cell 7** selesai, pindahkan 4 file yang terunduh (`model_cnn_cabai.keras`, `model_svm_cabai.pkl`, `scaler_svm.pkl`, dan `class_names.json`) ke dalam folder utama proyek (`cabe/`).

### 2. Buat Virtual Environment dan Pasang Dependensi
```bash
python3 -m venv venv

# Aktifkan di macOS / Linux
source venv/bin/activate

# Aktifkan di Windows
venv\Scripts\activate

# Pasang seluruh library
pip install -r requirements.txt
```

### 3. Siapkan Variabel Lingkungan (`.env`)
Salin file contoh lalu sesuaikan jika memakai MongoDB Atlas atau port lain:
```bash
cp .env.example .env
```

### 4. Jalankan Layanan MongoDB
Pilih salah satu cara berikut sesuai perangkat yang digunakan:

- **macOS (Homebrew):**
  ```bash
  brew services start mongodb-community
  ```
- **Ubuntu / Linux:**
  ```bash
  sudo systemctl start mongod
  ```
- **Docker:**
  ```bash
  docker run -d --name mongodb-cabai -p 27017:27017 mongo:7
  ```
- **MongoDB Atlas (Cloud):** isi nilai `MONGO_URI` di file `.env` dengan connection string cluster Atlas.

Untuk mengecek koneksi sekaligus mengisi 60 data historis awal pada 5 sentra cabai Bali (Subak Kintamani, Subak Baturiti, Subak Pelaga, Subak Petang, dan Kelompok Tani Pancasari), jalankan:
```bash
python3 database.py
```

### 5. Jalankan Backend REST API (Terminal 1)
```bash
uvicorn api:app --reload --host 127.0.0.1 --port 8000
```
Halaman dokumentasi Swagger UI bisa dibuka lewat `http://127.0.0.1:8000/docs`.

### 6. Jalankan Aplikasi Web Streamlit (Terminal 2)
```bash
streamlit run app.py
```
Antarmuka **Agri Chili** akan terbuka di browser pada alamat `http://localhost:8501`.

### 7. Jalankan Uji Otomatis API (`pytest`)
```bash
pytest -v tests/
```

## Daftar Endpoint REST API

| Method | Endpoint | Fungsi | Parameter Utama | Kode Respons |
| --- | --- | --- | --- | --- |
| `GET` | `/` | Mengecek status API, kesiapan model CNN & SVM, dan koneksi MongoDB | Tidak ada | `200` |
| `POST` | `/api/predict` | Validasi gambar JPG/PNG (maks. 5 MB), segmentasi HSV, prediksi CNN/SVM, dan simpan ke MongoDB | Form-data: `file`, `wilayah_subak`, `tanggal` (`YYYY-MM-DD`), `model_type` (`cnn`/`svm`) | `200`, `400`, `422`, `500`, `503` |
| `GET` | `/api/records` | Mengambil daftar riwayat pemeriksaan dengan `$lookup` antar koleksi | Query opsional: `wilayah`, `penyakit`, `limit` (1–500) | `200`, `422`, `500` |
| `GET` | `/api/statistics` | Menjalankan aggregation pipeline (`$lookup`, `$unwind`, `$facet`, `$sort`) untuk KPI, tren bulanan, sebaran wilayah, dan prioritas tindakan | Tidak ada | `200`, `500` |
| `DELETE` | `/api/records/{record_id}` | Menghapus data pemeriksaan (misalnya data uji coba) pada koleksi `hasil_prediksi` dan `data_input` | Path: `record_id` (ObjectId MongoDB) | `200`, `400`, `404`, `500` |

Setiap request yang masuk ke API juga dicatat oleh middleware ke file `api_server.log` (menggunakan `RotatingFileHandler` ukuran 10 MB, 7 arsip cadangan) beserta header respons `X-Process-Time-Ms`.

## Rencana Pemeliharaan Sistem

### 1. Penanganan *Model Drift* dan Pembaruan Dataset
- **Verifikasi Foto Lapangan:** Citra pelatihan dari Kaggle sebagian besar berlatar rapi, sedangkan foto dari kebun cabai di Kintamani, Baturiti, Pelaga, Petang, dan Pancasari sering terkena bayangan daun, tanah basah, atau pencahayaan mendung. Foto yang hasil prediksinya punya skor keyakinan di bawah `80%` ditandai untuk dicek ulang oleh petugas PPL sebelum ditambahkan ke kumpulan data latih berikutnya.
- **Pelatihan Ulang Berkala:** Lakukan *fine-tuning* ulang pada model CNN MobileNetV2 serta latih ulang SVM setiap satu siklus tanam (sekitar 3–4 bulan), atau lebih cepat jika rata-rata skor keyakinan bulanan di dashboard turun di bawah `85%`.
- **Pencatatan Versi Model:** Simpan artefak model baru dengan penanda versi (misalnya `model_cnn_cabai_v1.1.keras`) lalu uji dulu pada kumpulan data uji tetap (*holdout set*) sebelum mengganti file yang dipakai `api.py`.

### 2. Jadwal *Backup* dan Pemulihan MongoDB
- **Backup Harian Terjadwal:** Pasang *cron job* setiap pukul `02.00 WITA` memakai `mongodump` agar database `pdtt_cabai_db` tersimpan dalam bentuk arsip terkompresi:
  ```bash
  0 2 * * * mongodump --uri="mongodb://localhost:27017/pdtt_cabai_db" --archive="/backup/mongo/pdtt_cabai_$(date +\%Y\%m\%d).gz" --gzip
  ```
- **Penyimpanan Arsip:** Simpan cadangan harian selama 14 hari terakhir, arsip mingguan selama 3 bulan, dan salin arsip ke penyimpanan cloud terpisah agar aman bila server lokal bermasalah.
- **Uji Pemulihan (*Restore*):** Sebulan sekali, coba pulihkan arsip ke database uji memakai `mongorestore --gzip --archive=<nama_file>.gz` untuk memastikan indeks dan relasi `input_id` tetap utuh.

### 3. Keamanan REST API
- **Validasi Input di Sisi Server:** `api.py` membatasi tipe file hanya `image/jpeg` dan `image/png`, mengecek isi berkas lewat `cv2.imdecode` agar file rusak atau berkas non-gambar langsung ditolak (`HTTP 400`), membatasi ukuran maksimal `5 MB`, serta memeriksa format tanggal ISO dan pilihan model.
- **Pengaturan CORS & Konfigurasi Rahasia:** Daftar asal domain frontend diatur lewat variabel `ALLOWED_ORIGINS` di `.env` (file `.env` dikecualikan di `.gitignore`).
- **Penguatan untuk Tahap Produksi:** Jika aplikasi dipakai terbuka di jaringan publik, tambahkan autentikasi header `X-API-Key`, pembatasan jumlah permintaan (*rate limiting*, misalnya 30 permintaan/menit per IP pada `/api/predict`), serta jalankan di belakang reverse proxy Nginx dengan sertifikat HTTPS.

### 4. Pemantauan Log dan Kesehatan Server
- **Rotasi Log Otomatis:** File `api_server.log` memakai `RotatingFileHandler` (maksimal 10 MB per file, menyimpan 7 cadangan) agar log tidak memenuhi kapasitas disk.
- **Pengecekan Berkala:** Pantau endpoint `GET /` untuk memastikan server API, kedua model ML/DL, dan MongoDB tetap aktif. Periksa juga log secara rutin jika muncul lonjakan status `4xx`/`5xx` atau waktu inferensi melebihi `2000 ms`.

## Pembagian Tugas Kelompok 8

| No | Nama Anggota | NIM | Peran & Tanggung Jawab |
| --- | --- | --- | --- |
| 1 | I Dewa Gede Punia Atmaja | 220030750 | Pengumpulan & penataan dataset cabai, preprocessing, segmentasi HSV, ekstraksi fitur (RGB/HSV+GLCM & HOG+Warna), pelatihan & tuning model SVM dan CNN MobileNetV2, serta error analysis pada `PDTT_Kasus5_Cabai.ipynb`. |
| 2 | I Gede Nara Bayu Kusuma | 220030208 | Perancangan skema MongoDB 2 koleksi (`data_input` & `hasil_prediksi`), seeder 60 data historis Subak Bali, MongoDB aggregation pipeline (`database.py`), pengembangan REST API FastAPI + middleware log (`api.py`), serta pengujian otomatis (`tests/test_api.py`). |
| 3 | I Wayan Pandya Aryasuta Putra Gama | 220030770 | Perancangan antarmuka web dan dashboard pendukung keputusan Agri Chili (`app.py`, `.streamlit/config.toml`), integrasi API di frontend, penyusunan rekomendasi agronomis, dokumentasi `readme.md`, serta uji alur end-to-end dan bahan presentasi. |
