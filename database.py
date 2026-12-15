"""
database.py: Modul Basis Data NoSQL MongoDB
Proyek: Agri Chili - Deteksi Penyakit Daun Tanaman Cabai (Kasus 5)
        untuk Kelompok Tani / Subak di Bali
Mata Kuliah: Pengolahan Data Tidak Terstruktur (PDTT) - ITB STIKOM Bali
"""

from __future__ import annotations

import os
import random
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from bson import ObjectId
from pymongo import ASCENDING, DESCENDING, MongoClient
from pymongo.collection import Collection
from pymongo.database import Database

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

# ==============================================================================
# KONFIGURASI KONEKSI MONGODB (Lokal & MongoDB Atlas via Environment Variable)
# ==============================================================================
MONGO_URI: str = os.getenv("MONGO_URI", "mongodb://localhost:27017")
DB_NAME: str = os.getenv("MONGO_DB_NAME", "pdtt_cabai_db")

WILAYAH_SUBAK_LIST: List[str] = [
    "Subak Kintamani",
    "Subak Baturiti",
    "Subak Pelaga",
    "Subak Petang",
    "Kelompok Tani Pancasari",
]

CANONICAL_CLASSES: List[str] = [
    "Chili___Healthy",
    "Chili___Leaf_curl",
    "Chili___Leaf_spot",
    "Chili___Whitefly",
    "Chili___Yellowish",
]

PENYAKIT_INFO: Dict[str, Dict[str, Any]] = {
    "Chili___Healthy": {
        "nama_penyakit": "Daun Sehat (Healthy)",
        "rekomendasi": [
            "Pertahankan pemupukan berimbang (NPK, kalsium, dan pupuk organik matang) serta kebersihan gulma di sekitar bedengan cabai.",
            "Lakukan pengamatan rutin minimal dua kali seminggu pada bagian bawah daun untuk mendeteksi kutu kebul atau bercak sejak awal.",
            "Jaga jarak tanam dan pemasangan mulsa plastik perak agar kelembapan tajuk tetap terkendali dan pantulan cahaya menekan serangga vektor.",
        ],
    },
    "Chili___Leaf_curl": {
        "nama_penyakit": "Keriting Daun (Leaf Curl)",
        "rekomendasi": [
            "Cabut dan musnahkan tanaman cabai yang menunjukkan keriting parah sejak fase vegetatif awal agar tidak menjadi sumber penularan virus Gemini (Begomovirus).",
            "Kendalikan serangga penular (kutu kebul dan thrips) memakai perangkap likat kuning (yellow sticky trap) serta insektisida berbahan aktif abamektin atau imidakloprid secara bergilir sesuai dosis label.",
            "Bersihkan gulma inang virus seperti babadotan di pematang lahan dan laporkan sebaran kasus ke petugas PPL setempat untuk pengendalian serentak satu subak.",
            "Berikan pupuk daun mengandung unsur mikro (Zn, B, dan Ca) untuk membantu pemulihan tanaman yang masih bergejala ringan.",
        ],
    },
    "Chili___Leaf_spot": {
        "nama_penyakit": "Bercak Daun (Leaf Spot)",
        "rekomendasi": [
            "Petik dan buang daun bagian bawah yang memiliki bercak cokelat bermata katak (Cercospora capsici) lalu musnahkan jauh dari bedengan.",
            "Semprotkan fungisida protektan atau sistemik berbahan aktif mankozeb, klorotalonil, azoksistrobin, atau difenokonazol pada pagi atau sore hari sesuai anjuran.",
            "Perbaiki saluran drainase bedengan dan hindari penyiraman langsung ke tajuk daun agar permukaan daun tidak terlalu lembap.",
            "Terapkan rotasi tanaman dengan komoditas non-Solanaceae (misalnya kubis atau jagung) pada musim tanam berikutnya untuk memutus siklus jamur.",
        ],
    },
    "Chili___Whitefly": {
        "nama_penyakit": "Hama Kutu Kebul (Whitefly)",
        "rekomendasi": [
            "Pasang perangkap likat kuning (yellow sticky trap) sebanyak 40 sampai 50 lembar per hektare setinggi tajuk tanaman untuk menekan populasi Bemisia tabaci.",
            "Semprot bagian bawah permukaan daun menggunakan insektisida nabati (minyak mimba) atau bahan aktif diafentiuron, spiromesifen, atau tiametoksam secara bergilir agar hama tidak kebal.",
            "Gunakan tanaman penghalang (barrier) seperti jagung di tepi petak kebun guna menghambat migrasi kutu kebul dari lahan sekitar.",
            "Pantau gejala lanjutan berupa daun keriting atau menguning karena kutu kebul merupakan vektor utama virus kuning pada cabai.",
        ],
    },
    "Chili___Yellowish": {
        "nama_penyakit": "Daun Menguning (Yellowish)",
        "rekomendasi": [
            "Periksa penyebab penguningan: cek pH tanah (ideal 6,0 hingga 6,8) dan kondisi akar, serta pastikan tidak ada koloni kutu kebul di balik daun.",
            "Jika gejala disebabkan kekurangan hara (klorosis), berikan pemupukan susulan mengandung nitrogen, magnesium (dolomit/MgSO4), dan unsur mikro Fe sesuai kebutuhan lahan.",
            "Jika penguningan disertai tulang daun menebal atau mengeriting (indikasi virus kuning), segera isolasi tanaman sakit dan kendalikan serangga vektor secara serentak.",
            "Pastikan drainase lahan tidak tergenang agar perakaran cabai tetap sehat dalam menyerap unsur hara.",
        ],
    },
}

_client: Optional[MongoClient] = None


def get_client() -> MongoClient:
    """Mengembalikan singleton instance MongoClient."""
    global _client
    if _client is None:
        _client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
    return _client


def get_database() -> Database:
    """Mengembalikan instance database pdtt_cabai_db."""
    return get_client()[DB_NAME]


def get_collections() -> tuple[Collection, Collection]:
    """Mengembalikan tuple (data_input, hasil_prediksi)."""
    db = get_database()
    return db["data_input"], db["hasil_prediksi"]


def init_db(auto_seed: bool = True) -> Dict[str, Any]:
    """
    Membuat indeks pada kedua koleksi (`data_input` dan `hasil_prediksi`)
    serta menjalankan seeder otomatis jika koleksi masih kosong.
    """
    client = get_client()
    client.admin.command("ping")

    col_input, col_pred = get_collections()

    # Indeks untuk mempercepat pencarian, filter wilayah/penyakit, dan $lookup
    col_input.create_index([("wilayah_subak", ASCENDING)])
    col_input.create_index([("tanggal_input", DESCENDING)])
    col_pred.create_index([("input_id", ASCENDING)])
    col_pred.create_index([("kelas_prediksi", ASCENDING)])
    col_pred.create_index([("timestamp", DESCENDING)])

    seeded_count = 0
    if auto_seed and col_input.count_documents({}) == 0:
        seeded_count = seed_initial_data()

    return {
        "status": "connected",
        "database": DB_NAME,
        "total_data_input": col_input.count_documents({}),
        "total_hasil_prediksi": col_pred.count_documents({}),
        "seeded_records": seeded_count,
    }


def seed_initial_data(num_records: int = 60, seed: int = 42) -> int:
    """
    Mengisi 60 data historis dummy/anonim selama 4 bulan terakhir pada 5 sentra
    cabai Bali jika koleksi masih kosong. Tidak memuat NIK, nomor HP, atau data pribadi asli.
    """
    col_input, col_pred = get_collections()
    if col_input.count_documents({}) > 0:
        return 0

    rng = random.Random(seed)
    now_utc = datetime.now(timezone.utc)

    # Bobot probabilitas 5 kelas per wilayah:
    # [Healthy, Leaf_curl, Leaf_spot, Whitefly, Yellowish]
    wilayah_weights: Dict[str, List[float]] = {
        "Subak Kintamani": [0.15, 0.32, 0.18, 0.20, 0.15],
        "Kelompok Tani Pancasari": [0.20, 0.24, 0.26, 0.16, 0.14],
        "Subak Baturiti": [0.30, 0.18, 0.24, 0.13, 0.15],
        "Subak Petang": [0.38, 0.16, 0.18, 0.14, 0.14],
        "Subak Pelaga": [0.55, 0.10, 0.15, 0.10, 0.10],
    }

    models = ["CNN MobileNetV2", "SVM Warna+Tekstur"]
    resolutions = ["256x256", "512x512", "640x480", "1024x768"]

    inserted = 0
    for i in range(num_records):
        wilayah = WILAYAH_SUBAK_LIST[i % len(WILAYAH_SUBAK_LIST)]
        days_ago = rng.randint(0, 119)
        record_dt = now_utc - timedelta(days=days_ago, hours=rng.randint(0, 23))
        tanggal_str = record_dt.strftime("%Y-%m-%d")

        kelas = rng.choices(CANONICAL_CLASSES, weights=wilayah_weights[wilayah], k=1)[0]
        info = PENYAKIT_INFO[kelas]
        algoritma = rng.choices(models, weights=[0.65, 0.35], k=1)[0]

        if kelas == "Chili___Healthy":
            skor_keyakinan = round(rng.uniform(88.5, 99.2), 2)
            persentase_bercak = round(rng.uniform(0.0, 2.9), 2)
        elif kelas == "Chili___Leaf_spot":
            skor_keyakinan = round(rng.uniform(82.0, 97.8), 2)
            persentase_bercak = round(rng.uniform(12.0, 42.0), 2)
        elif kelas == "Chili___Yellowish":
            skor_keyakinan = round(rng.uniform(84.5, 98.4), 2)
            persentase_bercak = round(rng.uniform(28.0, 74.5), 2)
        elif kelas == "Chili___Whitefly":
            skor_keyakinan = round(rng.uniform(80.5, 96.5), 2)
            persentase_bercak = round(rng.uniform(10.0, 35.0), 2)
        else:  # Chili___Leaf_curl
            skor_keyakinan = round(rng.uniform(83.0, 98.0), 2)
            persentase_bercak = round(rng.uniform(14.5, 48.0), 2)

        slug_wilayah = wilayah.lower().replace(" ", "_")
        input_doc = {
            "nama_file": f"sampel_cabai_{slug_wilayah}_{i + 1:03d}.jpg",
            "wilayah_subak": wilayah,
            "tanggal_input": tanggal_str,
            "resolusi_asli": rng.choice(resolutions),
            "ukuran_kb": round(rng.uniform(40.0, 450.0), 2),
            "created_at": record_dt,
        }
        res_input = col_input.insert_one(input_doc)

        pred_doc = {
            "input_id": res_input.inserted_id,
            "algoritma_model": algoritma,
            "kelas_prediksi": kelas,
            "nama_penyakit": info["nama_penyakit"],
            "skor_keyakinan": skor_keyakinan,
            "persentase_bercak": persentase_bercak,
            "rekomendasi_penanganan": info["rekomendasi"],
            "timestamp": record_dt,
        }
        col_pred.insert_one(pred_doc)
        inserted += 1

    return inserted


def save_prediction_record(
    nama_file: str,
    wilayah_subak: str,
    tanggal_input: str,
    resolusi_asli: str,
    ukuran_kb: float,
    algoritma_model: str,
    kelas_prediksi: str,
    nama_penyakit: str,
    skor_keyakinan: float,
    persentase_bercak: float,
    rekomendasi_penanganan: List[str],
) -> Dict[str, str]:
    """
    Menyimpan metadata citra ke koleksi `data_input` dan hasil inferensi
    ke koleksi `hasil_prediksi` yang berelasi melalui `input_id` (ObjectId).
    """
    col_input, col_pred = get_collections()
    now_utc = datetime.now(timezone.utc)

    input_doc = {
        "nama_file": nama_file,
        "wilayah_subak": wilayah_subak,
        "tanggal_input": tanggal_input,
        "resolusi_asli": resolusi_asli,
        "ukuran_kb": round(float(ukuran_kb), 2),
        "created_at": now_utc,
    }
    res_input = col_input.insert_one(input_doc)

    pred_doc = {
        "input_id": res_input.inserted_id,
        "algoritma_model": algoritma_model,
        "kelas_prediksi": kelas_prediksi,
        "nama_penyakit": nama_penyakit,
        "skor_keyakinan": round(float(skor_keyakinan), 2),
        "persentase_bercak": round(float(persentase_bercak), 2),
        "rekomendasi_penanganan": rekomendasi_penanganan,
        "timestamp": now_utc,
    }
    res_pred = col_pred.insert_one(pred_doc)

    return {
        "input_id": str(res_input.inserted_id),
        "prediction_id": str(res_pred.inserted_id),
    }


def delete_prediction_record(record_id: str) -> Optional[Dict[str, str]]:
    """
    Menghapus satu data pemeriksaan berdasarkan `_id` pada `hasil_prediksi`
    (atau `input_id` terkait) beserta dokumen metadata pasangannya di `data_input`.
    Melempar ValueError jika format ObjectId tidak valid, dan mengembalikan None
    jika dokumen tidak ditemukan.
    """
    if not ObjectId.is_valid(record_id):
        raise ValueError(f"Format record_id '{record_id}' bukan ObjectId MongoDB yang valid.")

    obj_id = ObjectId(record_id)
    col_input, col_pred = get_collections()

    pred_doc = col_pred.find_one({"_id": obj_id})
    if pred_doc is None:
        pred_doc = col_pred.find_one({"input_id": obj_id})
    if pred_doc is None:
        return None

    pred_id = pred_doc["_id"]
    input_id = pred_doc.get("input_id")

    col_pred.delete_one({"_id": pred_id})
    if input_id is not None:
        col_input.delete_one({"_id": input_id})

    return {
        "deleted_prediction_id": str(pred_id),
        "deleted_input_id": str(input_id) if input_id is not None else "",
    }


def get_records(
    wilayah: Optional[str] = None,
    penyakit: Optional[str] = None,
    limit: int = 50,
) -> List[Dict[str, Any]]:
    """
    Mengambil daftar riwayat pemeriksaan dari MongoDB dengan menggabungkan
    koleksi `hasil_prediksi` dan `data_input` melalui $lookup dan $unwind.
    """
    _, col_pred = get_collections()

    pipeline: List[Dict[str, Any]] = [
        {
            "$lookup": {
                "from": "data_input",
                "localField": "input_id",
                "foreignField": "_id",
                "as": "input_meta",
            }
        },
        {"$unwind": "$input_meta"},
    ]

    match_stage: Dict[str, Any] = {}
    if wilayah and wilayah.strip() and wilayah.lower() != "semua":
        match_stage["input_meta.wilayah_subak"] = wilayah.strip()
    if penyakit and penyakit.strip() and penyakit.lower() != "semua":
        safe_penyakit = re.escape(penyakit.strip())
        match_stage["$or"] = [
            {"kelas_prediksi": penyakit.strip()},
            {"nama_penyakit": {"$regex": safe_penyakit, "$options": "i"}},
        ]

    if match_stage:
        pipeline.append({"$match": match_stage})

    pipeline.extend(
        [
            {"$sort": {"input_meta.tanggal_input": -1, "timestamp": -1}},
            {"$limit": max(1, min(int(limit), 500))},
            {
                "$project": {
                    "_id": {"$toString": "$_id"},
                    "input_id": {"$toString": "$input_id"},
                    "nama_file": "$input_meta.nama_file",
                    "wilayah_subak": "$input_meta.wilayah_subak",
                    "tanggal_input": "$input_meta.tanggal_input",
                    "resolusi_asli": "$input_meta.resolusi_asli",
                    "ukuran_kb": "$input_meta.ukuran_kb",
                    "algoritma_model": "$algoritma_model",
                    "kelas_prediksi": "$kelas_prediksi",
                    "nama_penyakit": "$nama_penyakit",
                    "skor_keyakinan": "$skor_keyakinan",
                    "persentase_bercak": "$persentase_bercak",
                    "rekomendasi_penanganan": "$rekomendasi_penanganan",
                    "timestamp": {
                        "$dateToString": {
                            "format": "%Y-%m-%d %H:%M:%S",
                            "date": "$timestamp",
                        }
                    },
                }
            },
        ]
    )

    return list(col_pred.aggregate(pipeline))


def _count_class_expr(class_name: str) -> Dict[str, Any]:
    """Helper ekspresi agregasi MongoDB untuk menghitung dokumen per kelas."""
    return {
        "$sum": {
            "$cond": [
                {"$eq": ["$kelas_prediksi", class_name]},
                1,
                0,
            ]
        }
    }


def get_dashboard_aggregation() -> Dict[str, Any]:
    """
    Menjalankan MongoDB Aggregation Pipeline ($lookup, $unwind, $facet, $sort)
    pada koleksi `hasil_prediksi` dan `data_input` untuk menghitung:
    1. Ringkasan KPI utama
    2. Total kasus per kelas penyakit cabai
    3. Distribusi kasus per wilayah Subak / kelompok tani
    4. Tren kasus per bulan
    5. Rekomendasi prioritas tindakan wilayah (SIAGA DARURAT / WASPADA / TERKENDALI)
    """
    _, col_pred = get_collections()

    pipeline: List[Dict[str, Any]] = [
        {
            "$lookup": {
                "from": "data_input",
                "localField": "input_id",
                "foreignField": "_id",
                "as": "input_meta",
            }
        },
        {"$unwind": "$input_meta"},
        {
            "$addFields": {
                "bulan": {"$substrBytes": ["$input_meta.tanggal_input", 0, 7]},
                "is_terinfeksi": {
                    "$cond": [
                        {"$ne": ["$kelas_prediksi", "Chili___Healthy"]},
                        1,
                        0,
                    ]
                },
            }
        },
        {
            "$facet": {
                "ringkasan_kpi": [
                    {
                        "$group": {
                            "_id": None,
                            "total_pemeriksaan": {"$sum": 1},
                            "total_terinfeksi": {"$sum": "$is_terinfeksi"},
                            "rata_rata_keyakinan": {"$avg": "$skor_keyakinan"},
                            "rata_rata_bercak": {"$avg": "$persentase_bercak"},
                            "total_healthy": _count_class_expr("Chili___Healthy"),
                            "total_leaf_curl": _count_class_expr("Chili___Leaf_curl"),
                            "total_leaf_spot": _count_class_expr("Chili___Leaf_spot"),
                            "total_whitefly": _count_class_expr("Chili___Whitefly"),
                            "total_yellowish": _count_class_expr("Chili___Yellowish"),
                        }
                    }
                ],
                "total_per_penyakit": [
                    {
                        "$group": {
                            "_id": {
                                "kelas_prediksi": "$kelas_prediksi",
                                "nama_penyakit": "$nama_penyakit",
                            },
                            "jumlah_kasus": {"$sum": 1},
                            "rata_rata_bercak": {"$avg": "$persentase_bercak"},
                            "rata_rata_keyakinan": {"$avg": "$skor_keyakinan"},
                        }
                    },
                    {"$sort": {"jumlah_kasus": -1}},
                    {
                        "$project": {
                            "_id": 0,
                            "kelas_prediksi": "$_id.kelas_prediksi",
                            "nama_penyakit": "$_id.nama_penyakit",
                            "jumlah_kasus": 1,
                            "rata_rata_bercak": {"$round": ["$rata_rata_bercak", 2]},
                            "rata_rata_keyakinan": {"$round": ["$rata_rata_keyakinan", 2]},
                        }
                    },
                ],
                "distribusi_per_wilayah": [
                    {
                        "$group": {
                            "_id": "$input_meta.wilayah_subak",
                            "total_kasus": {"$sum": 1},
                            "total_terinfeksi": {"$sum": "$is_terinfeksi"},
                            "healthy": _count_class_expr("Chili___Healthy"),
                            "leaf_curl": _count_class_expr("Chili___Leaf_curl"),
                            "leaf_spot": _count_class_expr("Chili___Leaf_spot"),
                            "whitefly": _count_class_expr("Chili___Whitefly"),
                            "yellowish": _count_class_expr("Chili___Yellowish"),
                            "rata_rata_bercak": {"$avg": "$persentase_bercak"},
                        }
                    },
                    {
                        "$addFields": {
                            "persentase_terinfeksi": {
                                "$round": [
                                    {
                                        "$multiply": [
                                            {"$divide": ["$total_terinfeksi", "$total_kasus"]},
                                            100,
                                        ]
                                    },
                                    2,
                                ]
                            }
                        }
                    },
                    {"$sort": {"persentase_terinfeksi": -1, "total_terinfeksi": -1}},
                    {
                        "$project": {
                            "_id": 0,
                            "wilayah_subak": "$_id",
                            "total_kasus": 1,
                            "total_terinfeksi": 1,
                            "healthy": 1,
                            "leaf_curl": 1,
                            "leaf_spot": 1,
                            "whitefly": 1,
                            "yellowish": 1,
                            "persentase_terinfeksi": 1,
                            "rata_rata_bercak": {"$round": ["$rata_rata_bercak", 2]},
                        }
                    },
                ],
                "tren_bulanan": [
                    {
                        "$group": {
                            "_id": {
                                "bulan": "$bulan",
                                "nama_penyakit": "$nama_penyakit",
                                "kelas_prediksi": "$kelas_prediksi",
                            },
                            "jumlah_kasus": {"$sum": 1},
                        }
                    },
                    {"$sort": {"_id.bulan": 1, "_id.kelas_prediksi": 1}},
                    {
                        "$project": {
                            "_id": 0,
                            "bulan": "$_id.bulan",
                            "kelas_prediksi": "$_id.kelas_prediksi",
                            "nama_penyakit": "$_id.nama_penyakit",
                            "jumlah_kasus": 1,
                        }
                    },
                ],
            }
        },
    ]

    result = list(col_pred.aggregate(pipeline))
    if not result:
        return {
            "ringkasan_kpi": {
                "total_pemeriksaan": 0,
                "total_terinfeksi": 0,
                "persentase_terinfeksi": 0.0,
                "rata_rata_keyakinan": 0.0,
                "rata_rata_bercak": 0.0,
                "total_healthy": 0,
                "total_leaf_curl": 0,
                "total_leaf_spot": 0,
                "total_whitefly": 0,
                "total_yellowish": 0,
            },
            "total_per_penyakit": [],
            "distribusi_per_wilayah": [],
            "tren_bulanan": [],
            "rekomendasi_prioritas": None,
        }

    data = result[0]
    kpi_raw = data["ringkasan_kpi"][0] if data["ringkasan_kpi"] else {}
    total_pemeriksaan = kpi_raw.get("total_pemeriksaan", 0)
    total_terinfeksi = kpi_raw.get("total_terinfeksi", 0)
    persentase_terinfeksi = (
        round((total_terinfeksi / total_pemeriksaan) * 100.0, 2)
        if total_pemeriksaan > 0
        else 0.0
    )

    kpi = {
        "total_pemeriksaan": total_pemeriksaan,
        "total_terinfeksi": total_terinfeksi,
        "persentase_terinfeksi": persentase_terinfeksi,
        "rata_rata_keyakinan": round(kpi_raw.get("rata_rata_keyakinan", 0.0) or 0.0, 2),
        "rata_rata_bercak": round(kpi_raw.get("rata_rata_bercak", 0.0) or 0.0, 2),
        "total_healthy": kpi_raw.get("total_healthy", 0),
        "total_leaf_curl": kpi_raw.get("total_leaf_curl", 0),
        "total_leaf_spot": kpi_raw.get("total_leaf_spot", 0),
        "total_whitefly": kpi_raw.get("total_whitefly", 0),
        "total_yellowish": kpi_raw.get("total_yellowish", 0),
    }

    wilayah_list = data["distribusi_per_wilayah"]
    rekomendasi_prioritas = None
    if wilayah_list:
        top_region = wilayah_list[0]
        disease_breakdown = {
            "Keriting Daun (Leaf Curl)": top_region.get("leaf_curl", 0),
            "Bercak Daun (Leaf Spot)": top_region.get("leaf_spot", 0),
            "Hama Kutu Kebul (Whitefly)": top_region.get("whitefly", 0),
            "Daun Menguning (Yellowish)": top_region.get("yellowish", 0),
        }
        penyakit_dominan, jumlah_dominan = max(
            disease_breakdown.items(), key=lambda kv: kv[1]
        )

        if top_region["total_terinfeksi"] > 0:
            pct_inf = top_region["persentase_terinfeksi"]
            if pct_inf >= 65.0:
                tingkat_urgensi = "TINGGI (Siaga Darurat)"
                tindakan = (
                    "Segera jadwalkan kunjungan penyuluhan lapangan bersama PPL, "
                    "eradikasi tanaman terserang berat, pasang perangkap likat kuning serentak, "
                    "dan salurkan bantuan pestisida/fungisida sesuai gejala dominan."
                )
            elif pct_inf >= 35.0:
                tingkat_urgensi = "SEDANG (Waspada)"
                tindakan = (
                    "Tingkatkan frekuensi pemantauan kebun dua kali seminggu, lakukan sanitasi "
                    "gulma inang dan daun bawah terinfeksi, serta siapkan penyemprotan preventif."
                )
            else:
                tingkat_urgensi = "RENDAH (Terkendali)"
                tindakan = (
                    "Kondisi serangan masih terkendali. Pertahankan pemupukan berimbang "
                    "serta pengamatan rutin agar gejala tidak meluas ke petak lain."
                )

            rekomendasi_prioritas = {
                "wilayah_prioritas": top_region["wilayah_subak"],
                "jumlah_terinfeksi": top_region["total_terinfeksi"],
                "total_sampel_wilayah": top_region["total_kasus"],
                "persentase_terinfeksi": pct_inf,
                "penyakit_dominan": penyakit_dominan,
                "jumlah_penyakit_dominan": jumlah_dominan,
                "rata_rata_bercak": top_region["rata_rata_bercak"],
                "tingkat_urgensi": tingkat_urgensi,
                "pesan_rekomendasi": (
                    f"{top_region['wilayah_subak']} mencatat proporsi infeksi daun cabai "
                    f"tertinggi sebesar {pct_inf}% ({top_region['total_terinfeksi']} dari "
                    f"{top_region['total_kasus']} sampel, rata-rata area gejala "
                    f"{top_region['rata_rata_bercak']}%). Kasus paling banyak adalah "
                    f"{penyakit_dominan} ({jumlah_dominan} sampel). {tindakan}"
                ),
            }
        else:
            rekomendasi_prioritas = {
                "wilayah_prioritas": top_region["wilayah_subak"],
                "jumlah_terinfeksi": 0,
                "total_sampel_wilayah": top_region["total_kasus"],
                "persentase_terinfeksi": 0.0,
                "penyakit_dominan": "Tidak Ada",
                "jumlah_penyakit_dominan": 0,
                "rata_rata_bercak": top_region["rata_rata_bercak"],
                "tingkat_urgensi": "RENDAH (Terkendali)",
                "pesan_rekomendasi": (
                    "Seluruh sampel daun cabai yang masuk saat ini terdeteksi sehat. "
                    "Pertahankan sanitasi lahan dan pengamatan rutin di seluruh wilayah Subak."
                ),
            }

    return {
        "ringkasan_kpi": kpi,
        "total_per_penyakit": data["total_per_penyakit"],
        "distribusi_per_wilayah": wilayah_list,
        "tren_bulanan": data["tren_bulanan"],
        "rekomendasi_prioritas": rekomendasi_prioritas,
    }


if __name__ == "__main__":
    status = init_db(auto_seed=True)
    print("Inisialisasi MongoDB berhasil:", status)
    agg = get_dashboard_aggregation()
    print("Ringkasan KPI:", agg["ringkasan_kpi"])
    print("Prioritas Penyuluhan:", agg["rekomendasi_prioritas"])
