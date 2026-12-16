# Agri Chili: Sistem Deteksi Penyakit Daun Cabai untuk Subak di Bali (PDTT Kasus 5)

Kelompok 8 membangun aplikasi **Agri Chili** sebagai tugas proyek mata kuliah **Pengolahan Data Tidak Terstruktur (PDTT)** Semester Ganjil 2026/2027 di **ITB STIKOM Bali**. Melalui foto daun cabai, pengurus Subak dan kelompok tani bisa mengenali jenis penyakit lebih awal. Aplikasi ini ikut menghitung perkiraan luas area gejala serta memetakan sebaran kasus per wilayah di dashboard.

- **Kasus Proyek:** Kasus 5 (Deteksi Penyakit Daun Tanaman Cabai untuk Kelompok Tani / Subak di Bali)
- **Mata Kuliah:** Pengolahan Data Tidak Terstruktur (PDTT), Semester Ganjil 2026/2027
- **Institusi:** Institut Teknologi dan Bisnis (ITB) STIKOM Bali
- **Dosen Pengampu:** Ir. Putu Adi Guna Permana, S.Kom., M.Kom., IPM, ASEAN Eng.
- **Tim Pengembang:** Kelompok 8

## Arsitektur dan Alur Data

Setiap foto daun yang masuk melewati rangkaian proses berikut hingga tampil di dashboard pemantauan:

`Unggah Foto Daun -> Validasi & Preprocessing -> Segmentasi HSV & Ekstraksi Fitur (RGB/HSV+GLCM 113-D dan HOG+Warna 432-D) -> Inferensi CNN MobileNetV2 / SVM -> Penyimpanan MongoDB (2 Koleksi + Aggregation Pipeline) -> REST API FastAPI -> Web Deteksi & Dashboard Streamlit`

Data riwayat pemeriksaan yang dipakai pada tahap simulasi seluruhnya bersifat dummy dan anonim. Sistem tidak menyimpan nama asli petani, NIK, nomor telepon, maupun identitas pribadi lainnya.

## Ringkasan Hasil Eksperimen

Pelatihan dan evaluasi model dijalankan pada notebook `PDTT_Kasus5_Cabai.ipynb` dengan pembagian data terstratifikasi 80:20 (**388 citra latih** dan **97 citra uji**):

- **SVM (RGB/HSV + GLCM 113-D):** akurasi uji **45,36%**.
- **SVM Tuned (HOG + Warna 432-D, GridSearchCV 5-Fold):** akurasi uji **49,48%** dengan Macro F1 **49,99%**.
- **CNN MobileNetV2 (Transfer Learning):** akurasi uji **75,26%** dengan Macro F1 **74,01%**.
- **Pengujian Otomatis API:** **18/18** kasus uji `pytest` lulus seluruhnya.

## Susunan Folder Proyek

```text
agri-chili-kelompok8-pdtt/
├── .env.example                # Templat variabel MONGO_URI, ALLOWED_ORIGINS, dan API_BASE_URL
├── .gitignore                  # Mengecualikan .env, venv/, api_server.log, serta berkas *.keras & *.pkl
├── .streamlit/
│   └── config.toml             # Konfigurasi palet warna dan font antarmuka Streamlit
├── PDTT_Kasus5_Cabai.ipynb     # Notebook pelatihan Colab (Cell 1 sampai Cell 7, termasuk 4B & 6B)
├── database.py                 # Koneksi MongoDB pdtt_cabai_db, 2 koleksi, seeder 60 data Subak, & agregasi
├── api.py                      # Backend REST API FastAPI (5 endpoint, validasi input, CORS, log rotasi)
├── app.py                      # Frontend deteksi penyakit dan dashboard pemantauan (Streamlit)
├── tests/
│   └── test_api.py             # Pengujian otomatis endpoint, validasi, ekstraksi fitur, dan segmentasi HSV
├── requirements.txt            # Daftar dependensi Python proyek
├── readme.md                   # Dokumentasi instalasi, daftar API, pemeliharaan, dan pembagian tugas
│
├── # Artefak model keluaran Cell 7 Colab (tidak ikut masuk git; salin ke folder ini saat menjalankan API):
├── model_cnn_cabai.keras
├── model_svm_cabai.pkl
├── scaler_svm.pkl
└── class_names.json
```

## Dataset dan Keterangan Lisensi

- **Sumber Dataset:** Chili Plant Disease Dataset (`ahmadalmahsiri/chili-plant-disease` di Kaggle)
- **Tautan:** `https://www.kaggle.com/datasets/ahmadalmahsiri/chili-plant-disease`
- **Jumlah Citra:** **500 citra mentah** yang tersaring menjadi **485 citra unik** setelah deduplikasi lintas folder *train/val/test* (di atas syarat minimum 300 citra).
- **Daftar 5 Kelas Kanonik:**
  1. `Chili___Healthy`: Daun Sehat (Healthy)
  2. `Chili___Leaf_curl`: Keriting Daun (Leaf Curl)
  3. `Chili___Leaf_spot`: Bercak Daun (Leaf Spot)
  4. `Chili___Whitefly`: Hama Kutu Kebul (Whitefly)
  5. `Chili___Yellowish`: Daun Menguning (Yellowish)
- **Catatan Lisensi:** Pembuat dataset di halaman Kaggle tidak menuliskan jenis lisensi terbuka secara eksplisit. Pengunduhan dilakukan memakai `kagglehub` dan penggunaannya dibatasi untuk keperluan kuliah, praktikum, dan evaluasi akademik dengan tetap mencantumkan sumber asli.

## Panduan Instalasi dan Menjalankan Aplikasi

### 1. Ekspor Artefak Model dari Google Colab
1. Buka berkas `PDTT_Kasus5_Cabai.ipynb` di Google Colab.
2. Pilih akselerator GPU T4 lewat menu *Runtime -> Change runtime type*.
3. Jalankan seluruh sel secara berurutan dari **Cell 1** hingga **Cell 7**.
4. Setelah **Cell 7** selesai, pindahkan empat file unduhan (`model_cnn_cabai.keras`, `model_svm_cabai.pkl`, `scaler_svm.pkl`, dan `class_names.json`) ke direktori utama proyek.

### 2. Siapkan Virtual Environment dan Dependensi
```bash
python3 -m venv venv

# Aktifkan pada macOS / Linux
source venv/bin/activate

# Aktifkan pada Windows
venv\Scripts\activate

# Pasang seluruh pustaka Python
pip install -r requirements.txt
```

### 3. Buat Berkas Variabel Lingkungan (`.env`)
Salin berkas contoh berikut, lalu ubah isinya apabila memakai MongoDB Atlas atau port berbeda:
```bash
cp .env.example .env
```

### 4. Aktifkan MongoDB dan Isi Data Awal
Pilih salah satu metode yang sesuai dengan sistem operasi Anda:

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
- **MongoDB Atlas (Cloud):** tulis connection string cluster pada variabel `MONGO_URI` di dalam `.env`.

Untuk menguji koneksi sekaligus mengisi **60 data historis** pada lima wilayah (Subak Kintamani, Subak Baturiti, Subak Pelaga, Subak Petang, dan Kelompok Tani Pancasari), jalankan perintah ini:
```bash
python3 database.py
```

### 5. Jalankan Server REST API (Terminal 1)
```bash
uvicorn api:app --reload --host 127.0.0.1 --port 8000
```
Swagger UI dapat dibuka di browser lewat alamat `http://127.0.0.1:8000/docs`.

### 6. Jalankan Antarmuka Web Streamlit (Terminal 2)
```bash
streamlit run app.py
```
Aplikasi **Agri Chili** akan tersedia di alamat `http://localhost:8501`.

### 7. Jalankan Pengujian Otomatis (`pytest`)
```bash
pytest -v tests/
```

## Ringkasan Endpoint REST API

| Method | Endpoint | Kegunaan | Parameter Utama | Kode Respons |
| --- | --- | --- | --- | --- |
| `GET` | `/` | Mengecek status API, kesiapan model CNN & SVM, serta koneksi MongoDB | Tidak ada | `200` |
| `POST` | `/api/predict` | Validasi gambar JPG/PNG (maks. 5 MB), segmentasi HSV, klasifikasi CNN/SVM, lalu simpan ke MongoDB | Form-data: `file`, `wilayah_subak`, `tanggal` (`YYYY-MM-DD`), `model_type` (`cnn`/`svm`) | `200`, `400`, `422`, `500`, `503` |
| `GET` | `/api/records` | Mengambil riwayat pemeriksaan gabungan koleksi `hasil_prediksi` dan `data_input` memakai `$lookup` | Query opsional: `wilayah`, `penyakit`, `limit` (1 sampai 500) | `200`, `422`, `500` |
| `GET` | `/api/statistics` | Menjalankan aggregation pipeline (`$lookup`, `$unwind`, `$facet`, `$sort`) untuk KPI, tren, sebaran wilayah, dan prioritas | Tidak ada | `200`, `500` |
| `DELETE` | `/api/records/{record_id}` | Menghapus satu pasangan data pemeriksaan pada `hasil_prediksi` dan `data_input` | Path: `record_id` (ObjectId MongoDB) | `200`, `400`, `404`, `500` |

Middleware di `api.py` mencatat setiap permintaan ke berkas `api_server.log` menggunakan `RotatingFileHandler` (batas 10 MB, 7 arsip cadangan) dan menyisipkan header `X-Process-Time-Ms`.

## Rencana Pemeliharaan Sistem

### 1. Pemantauan *Model Drift* dan Pembaruan Dataset
- **Kurasi Foto Lapangan:** Citra Kaggle umumnya berlatar bersih, berbeda dari foto kebun di Kintamani, Baturiti, Pelaga, Petang, maupun Pancasari yang sering terkena bayangan daun atau cuaca mendung. Prediksi dengan skor keyakinan di bawah `80%` ditandai untuk diverifikasi petugas PPL sebelum dimasukkan ke set pelatihan baru.
- **Jadwal Latih Ulang:** Lakukan *fine-tuning* CNN MobileNetV2 serta latih ulang SVM setiap satu siklus tanam (3 sampai 4 bulan). Jadwal dipercepat apabila rata-rata keyakinan bulanan pada dashboard turun di bawah `85%`.
- **Versioning Artefak:** Beri penanda versi pada model hasil latih ulang (misalnya `model_cnn_cabai_v1.1.keras`), lalu uji memakai *holdout set* tetap sebelum menggantikan berkas produksi di `api.py`.

### 2. Pencadangan dan Pemulihan MongoDB
- **Backup Harian Otomatis:** Atur *cron job* setiap pukul `02.00 WITA` memakai `mongodump` agar database `pdtt_cabai_db` tersimpan dalam arsip gzip:
  ```bash
  0 2 * * * mongodump --uri="mongodb://localhost:27017/pdtt_cabai_db" --archive="/backup/mongo/pdtt_cabai_$(date +\%Y\%m\%d).gz" --gzip
  ```
- **Retensi Cadangan:** Pertahankan backup harian selama 14 hari dan arsip mingguan selama 3 bulan, lalu unggah salinannya ke penyimpanan cloud terpisah.
- **Simulasi Restore:** Uji pemulihan sebulan sekali ke database sementara lewat perintah `mongorestore --gzip --archive=<nama_file>.gz` untuk memastikan relasi `input_id` dan indeks tetap utuh.

### 3. Keamanan REST API
- **Validasi Berkas di Server:** `api.py` hanya menerima tipe `image/jpeg` dan `image/png`, memeriksa struktur gambar via `cv2.imdecode` agar berkas rusak langsung ditolak (`HTTP 400`), membatasi ukuran maksimal `5 MB`, serta memvalidasi tanggal ISO dan pilihan model.
- **CORS dan Konfigurasi Lokal:** Domain frontend yang diizinkan diatur melalui `ALLOWED_ORIGINS` pada berkas `.env` yang dikecualikan dari repositori.
- **Peningkatan untuk Jaringan Publik:** Apabila sistem dibuka ke internet, tambahkan autentikasi header `X-API-Key`, pembatasan laju permintaan (*rate limit*, contohnya 30 request/menit per IP pada `/api/predict`), serta reverse proxy Nginx dengan sertifikat HTTPS.

### 4. Pengawasan Log dan Kinerja Server
- **Rotasi Log Otomatis:** Berkas `api_server.log` dibatasi 10 MB per berkas dengan 7 cadangan agar kapasitas disk tidak cepat penuh.
- **Pengecekan Kesehatan Layanan:** Cek endpoint `GET /` secara rutin guna memastikan API, kedua model, dan MongoDB tetap aktif. Tinjau isi log jika terjadi lonjakan respons `4xx`/`5xx` atau waktu inferensi melewati `2000 ms`.

## Pembagian Tugas Kelompok 8

| No | Nama Anggota | NIM | Tanggung Jawab Utama |
| --- | --- | --- | --- |
| 1 | I Dewa Gede Punia Atmaja | 220030750 | Penyiapan dataset cabai, preprocessing, segmentasi HSV, ekstraksi fitur (RGB/HSV+GLCM & HOG+Warna), pelatihan serta tuning SVM dan CNN MobileNetV2, hingga error analysis di `PDTT_Kasus5_Cabai.ipynb`. |
| 2 | I Gede Nara Bayu Kusuma | 220030208 | Perancangan skema 2 koleksi MongoDB (`data_input` & `hasil_prediksi`), seeder 60 data historis Subak Bali, aggregation pipeline (`database.py`), REST API FastAPI beserta middleware logging (`api.py`), dan pengujian otomatis (`tests/test_api.py`). |
| 3 | I Wayan Pandya Aryasuta Putra Gama | 220030770 | Pembangunan antarmuka deteksi dan dashboard keputusan Agri Chili (`app.py`, `.streamlit/config.toml`), integrasi endpoint REST API di frontend, penyusunan rekomendasi lapangan, penulisan `readme.md`, serta pengujian alur end-to-end dan materi presentasi. |
