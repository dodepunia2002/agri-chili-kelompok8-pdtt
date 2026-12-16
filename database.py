"""Modul koneksi, penyimpanan, dan agregasi MongoDB untuk Agri Chili (Kasus 5 PDTT)."""

from __future__ import annotations

import os
import random
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from bson import ObjectId
from pymongo import ASCENDING, DESCENDING, MongoClient
from pymongo.collection import Collection
from pymongo.database import Database

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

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
            "Lanjutkan pemupukan berimbang (NPK, kalsium, dan kompos matang) serta bersihkan gulma di sekitar bedengan.",
            "Periksa bagian bawah daun minimal dua kali seminggu supaya gejala bercak atau kutu kebul cepat terlihat.",
            "Pertahankan jarak tanam yang lega dan gunakan mulsa plastik perak untuk menekan serangga vektor.",
        ],
    },
    "Chili___Leaf_curl": {
        "nama_penyakit": "Keriting Daun (Leaf Curl)",
        "rekomendasi": [
            "Cabut dan musnahkan tanaman yang sudah keriting berat sejak fase awal agar virus Gemini (Begomovirus) tidak menyebar.",
            "Pasang perangkap likat kuning dan rotasi insektisida berbahan aktif abamektin atau imidakloprid sesuai dosis label untuk menekan kutu kebul serta thrips.",
            "Bersihkan gulma inang seperti babadotan di pematang, lalu koordinasikan pengendalian serentak satu subak bersama petugas PPL.",
            "Tambahkan pupuk daun mikro (Zn, B, Ca) bagi tanaman yang baru menunjukkan gejala ringan.",
        ],
    },
    "Chili___Leaf_spot": {
        "nama_penyakit": "Bercak Daun (Leaf Spot)",
        "rekomendasi": [
            "Petik daun bawah yang menunjukkan bercak cokelat bermata katak (Cercospora capsici), lalu bakar atau kubur jauh dari petak tanam.",
            "Aplikasikan fungisida berbahan aktif mankozeb, klorotalonil, azoksistrobin, atau difenokonazol pada pagi atau sore hari sesuai aturan pakai.",
            "Benahi saluran drainase bedengan dan hindari menyiram langsung ke tajuk daun agar kelembapan tidak memicu jamur.",
            "Gilir tanaman dengan komoditas di luar famili Solanaceae (misalnya kubis atau jagung) pada musim tanam berikutnya.",
        ],
    },
    "Chili___Whitefly": {
        "nama_penyakit": "Hama Kutu Kebul (Whitefly)",
        "rekomendasi": [
            "Pasang 40 sampai 50 lembar perangkap likat kuning per hektare setinggi tajuk cabai untuk menurunkan populasi Bemisia tabaci.",
            "Arahkan semprotan ke permukaan bawah daun memakai minyak mimba atau insektisida bergilir (diafentiuron, spiromesifen, tiametoksam) guna mencegah resistensi.",
            "Tanam jagung di tepi petak sebagai penghalang alami migrasi kutu kebul dari lahan tetangga.",
            "Amati munculnya daun keriting atau menguning karena kutu kebul membawa virus kuning pada tanaman cabai.",
        ],
    },
    "Chili___Yellowish": {
        "nama_penyakit": "Daun Menguning (Yellowish)",
        "rekomendasi": [
            "Ukur pH tanah (rentang ideal 6,0 sampai 6,8), cek kondisi perakaran, dan periksa koloni kutu kebul di balik daun.",
            "Bila menguning akibat defisiensi hara, susulkan pupuk nitrogen, magnesium (dolomit atau MgSO4), serta unsur mikro Fe.",
            "Bila tulang daun ikut menebal atau mengeriting, segera isolasi tanaman sakit dan kendalikan vektor serentak di satu hamparan.",
            "Pastikan air tidak menggenang di bedengan agar penyerapan nutrisi oleh akar tetap lancar.",
        ],
    },
}

# Rentang simulasi (keyakinan %, luas gejala %) untuk data historis per kelas
_SEED_METRIC_RANGES: Dict[str, Tuple[Tuple[float, float], Tuple[float, float]]] = {
    "Chili___Healthy": ((88.5, 99.2), (0.0, 2.9)),
    "Chili___Leaf_spot": ((82.0, 97.8), (12.0, 42.0)),
    "Chili___Yellowish": ((84.5, 98.4), (28.0, 74.5)),
    "Chili___Whitefly": ((80.5, 96.5), (10.0, 35.0)),
    "Chili___Leaf_curl": ((83.0, 98.0), (14.5, 48.0)),
}

# Bobot distribusi 5 kelas [Healthy, Leaf_curl, Leaf_spot, Whitefly, Yellowish] per sentra
_SUBAK_CLASS_WEIGHTS: Dict[str, List[float]] = {
    "Subak Kintamani": [0.15, 0.32, 0.18, 0.20, 0.15],
    "Kelompok Tani Pancasari": [0.20, 0.24, 0.26, 0.16, 0.14],
    "Subak Baturiti": [0.30, 0.18, 0.24, 0.13, 0.15],
    "Subak Petang": [0.38, 0.16, 0.18, 0.14, 0.14],
    "Subak Pelaga": [0.55, 0.10, 0.15, 0.10, 0.10],
}

_SEED_MODELS: Tuple[str, str] = ("CNN MobileNetV2", "SVM Warna+Tekstur")
_SEED_RESOLUTIONS: Tuple[str, ...] = ("256x256", "512x512", "640x480", "1024x768")

_mongo_client: Optional[MongoClient] = None


def get_client() -> MongoClient:
    """Mengembalikan koneksi tunggal MongoClient."""
    global _mongo_client
    if _mongo_client is None:
        _mongo_client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
    return _mongo_client


def get_database() -> Database:
    """Mengakses database utama pdtt_cabai_db."""
    return get_client()[DB_NAME]


def get_collections() -> tuple[Collection, Collection]:
    """Mengembalikan pasangan koleksi (data_input, hasil_prediksi)."""
    db = get_database()
    return db["data_input"], db["hasil_prediksi"]


def _base_lookup_stages() -> List[Dict[str, Any]]:
    """Tahap awal penggabungan hasil_prediksi dengan metadata pada data_input."""
    return [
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


def _count_class_expr(leaf_class: str) -> Dict[str, Any]:
    return {
        "$sum": {
            "$cond": [{"$eq": ["$kelas_prediksi", leaf_class]}, 1, 0],
        }
    }


def _empty_kpi_summary() -> Dict[str, Any]:
    return {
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
    }


def init_db(auto_seed: bool = True) -> Dict[str, Any]:
    """Memverifikasi koneksi MongoDB, memasang indeks, dan mengisi data awal bila kosong."""
    get_client().admin.command("ping")
    meta_col, pred_col = get_collections()

    meta_col.create_index([("wilayah_subak", ASCENDING)])
    meta_col.create_index([("tanggal_input", DESCENDING)])
    pred_col.create_index([("input_id", ASCENDING)])
    pred_col.create_index([("kelas_prediksi", ASCENDING)])
    pred_col.create_index([("timestamp", DESCENDING)])

    seeded_total = 0
    if auto_seed and meta_col.count_documents({}) == 0:
        seeded_total = seed_initial_data()

    return {
        "status": "connected",
        "database": DB_NAME,
        "total_data_input": meta_col.count_documents({}),
        "total_hasil_prediksi": pred_col.count_documents({}),
        "seeded_records": seeded_total,
    }


def _generate_seed_pair(
    rng: random.Random,
    sample_index: int,
    reference_utc: datetime,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    subak_name = WILAYAH_SUBAK_LIST[sample_index % len(WILAYAH_SUBAK_LIST)]
    sample_dt = reference_utc - timedelta(
        days=rng.randint(0, 119),
        hours=rng.randint(0, 23),
    )

    leaf_class = rng.choices(
        CANONICAL_CLASSES,
        weights=_SUBAK_CLASS_WEIGHTS[subak_name],
        k=1,
    )[0]
    disease_meta = PENYAKIT_INFO[leaf_class]
    chosen_algo = rng.choices(_SEED_MODELS, weights=[0.65, 0.35], k=1)[0]

    conf_bounds, lesion_bounds = _SEED_METRIC_RANGES[leaf_class]
    conf_score = round(rng.uniform(*conf_bounds), 2)
    lesion_pct = round(rng.uniform(*lesion_bounds), 2)

    subak_slug = subak_name.lower().replace(" ", "_")
    meta_doc = {
        "nama_file": f"sampel_cabai_{subak_slug}_{sample_index + 1:03d}.jpg",
        "wilayah_subak": subak_name,
        "tanggal_input": sample_dt.strftime("%Y-%m-%d"),
        "resolusi_asli": rng.choice(_SEED_RESOLUTIONS),
        "ukuran_kb": round(rng.uniform(40.0, 450.0), 2),
        "created_at": sample_dt,
    }
    pred_doc = {
        "algoritma_model": chosen_algo,
        "kelas_prediksi": leaf_class,
        "nama_penyakit": disease_meta["nama_penyakit"],
        "skor_keyakinan": conf_score,
        "persentase_bercak": lesion_pct,
        "rekomendasi_penanganan": disease_meta["rekomendasi"],
        "timestamp": sample_dt,
    }
    return meta_doc, pred_doc


def seed_initial_data(num_records: int = 60, seed: int = 42) -> int:
    """Mengisi data historis simulasi anonim selama 4 bulan terakhir untuk 5 sentra cabai Bali."""
    meta_col, pred_col = get_collections()
    if meta_col.count_documents({}) > 0:
        return 0

    rng = random.Random(seed)
    now_utc = datetime.now(timezone.utc)
    inserted_count = 0

    for seq in range(num_records):
        meta_doc, pred_doc = _generate_seed_pair(rng, seq, now_utc)
        inserted_meta = meta_col.insert_one(meta_doc)
        pred_doc["input_id"] = inserted_meta.inserted_id
        pred_col.insert_one(pred_doc)
        inserted_count += 1

    return inserted_count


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
    """Menyimpan metadata foto ke data_input dan hasil inferensi terkait ke hasil_prediksi."""
    meta_col, pred_col = get_collections()
    recorded_at = datetime.now(timezone.utc)

    meta_entry = {
        "nama_file": nama_file,
        "wilayah_subak": wilayah_subak,
        "tanggal_input": tanggal_input,
        "resolusi_asli": resolusi_asli,
        "ukuran_kb": round(float(ukuran_kb), 2),
        "created_at": recorded_at,
    }
    meta_result = meta_col.insert_one(meta_entry)

    pred_entry = {
        "input_id": meta_result.inserted_id,
        "algoritma_model": algoritma_model,
        "kelas_prediksi": kelas_prediksi,
        "nama_penyakit": nama_penyakit,
        "skor_keyakinan": round(float(skor_keyakinan), 2),
        "persentase_bercak": round(float(persentase_bercak), 2),
        "rekomendasi_penanganan": rekomendasi_penanganan,
        "timestamp": recorded_at,
    }
    pred_result = pred_col.insert_one(pred_entry)

    return {
        "input_id": str(meta_result.inserted_id),
        "prediction_id": str(pred_result.inserted_id),
    }


def delete_prediction_record(record_id: str) -> Optional[Dict[str, str]]:
    """Menghapus pasangan dokumen pemeriksaan dari hasil_prediksi dan data_input."""
    if not ObjectId.is_valid(record_id):
        raise ValueError(
            f"Nilai record_id '{record_id}' tidak sesuai format ObjectId MongoDB."
        )

    target_oid = ObjectId(record_id)
    meta_col, pred_col = get_collections()

    found_pred = pred_col.find_one({"_id": target_oid}) or pred_col.find_one(
        {"input_id": target_oid}
    )
    if found_pred is None:
        return None

    pred_oid = found_pred["_id"]
    linked_input_oid = found_pred.get("input_id")

    pred_col.delete_one({"_id": pred_oid})
    if linked_input_oid is not None:
        meta_col.delete_one({"_id": linked_input_oid})

    return {
        "deleted_prediction_id": str(pred_oid),
        "deleted_input_id": str(linked_input_oid) if linked_input_oid is not None else "",
    }


def get_records(
    wilayah: Optional[str] = None,
    penyakit: Optional[str] = None,
    limit: int = 50,
) -> List[Dict[str, Any]]:
    """Mengambil daftar riwayat pemeriksaan hasil join koleksi hasil_prediksi dan data_input."""
    _, pred_col = get_collections()
    pipeline = _base_lookup_stages()

    criteria: Dict[str, Any] = {}
    if wilayah and wilayah.strip() and wilayah.strip().lower() != "semua":
        criteria["input_meta.wilayah_subak"] = wilayah.strip()

    if penyakit and penyakit.strip() and penyakit.strip().lower() != "semua":
        cleaned_query = penyakit.strip()
        escaped_pattern = re.escape(cleaned_query)
        criteria["$or"] = [
            {"kelas_prediksi": cleaned_query},
            {"nama_penyakit": {"$regex": escaped_pattern, "$options": "i"}},
        ]

    if criteria:
        pipeline.append({"$match": criteria})

    capped_limit = max(1, min(int(limit), 500))
    pipeline.extend(
        [
            {"$sort": {"input_meta.tanggal_input": -1, "timestamp": -1}},
            {"$limit": capped_limit},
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

    return list(pred_col.aggregate(pipeline))


def _classify_urgency(infection_pct: float) -> Tuple[str, str]:
    if infection_pct >= 65.0:
        return (
            "TINGGI (Siaga Darurat)",
            "Jadwalkan segera kunjungan lapangan bersama PPL, cabut tanaman yang terserang berat, "
            "pasang perangkap likat kuning serentak, dan salurkan pestisida atau fungisida sesuai gejala terbanyak.",
        )
    if infection_pct >= 35.0:
        return (
            "SEDANG (Waspada)",
            "Naikkan jadwal pengecekan kebun menjadi dua kali seminggu, bersihkan gulma inang "
            "serta daun bawah yang bergejala, lalu siapkan penyemprotan pencegahan.",
        )
    return (
        "RENDAH (Terkendali)",
        "Tingkat serangan masih rendah. Jaga pemupukan berimbang dan pengamatan berkala "
        "supaya gejala tidak merembet ke bedengan lain.",
    )


def _build_priority_advisory(top_subak: Dict[str, Any]) -> Dict[str, Any]:
    infected_cases = top_subak["total_terinfeksi"]
    if infected_cases <= 0:
        return {
            "wilayah_prioritas": top_subak["wilayah_subak"],
            "jumlah_terinfeksi": 0,
            "total_sampel_wilayah": top_subak["total_kasus"],
            "persentase_terinfeksi": 0.0,
            "penyakit_dominan": "Tidak Ada",
            "jumlah_penyakit_dominan": 0,
            "rata_rata_bercak": top_subak["rata_rata_bercak"],
            "tingkat_urgensi": "RENDAH (Terkendali)",
            "pesan_rekomendasi": (
                "Semua sampel daun cabai yang tercatat berada dalam kondisi sehat. "
                "Teruskan perawatan sanitasi lahan dan pemantauan rutin di tiap wilayah Subak."
            ),
        }

    disease_counts = {
        "Keriting Daun (Leaf Curl)": top_subak.get("leaf_curl", 0),
        "Bercak Daun (Leaf Spot)": top_subak.get("leaf_spot", 0),
        "Hama Kutu Kebul (Whitefly)": top_subak.get("whitefly", 0),
        "Daun Menguning (Yellowish)": top_subak.get("yellowish", 0),
    }
    dominant_name, dominant_count = max(disease_counts.items(), key=lambda item: item[1])

    infection_rate = top_subak["persentase_terinfeksi"]
    urgency_label, action_note = _classify_urgency(infection_rate)
    advisory_text = (
        f"{top_subak['wilayah_subak']} menunjukkan persentase infeksi tertinggi sebesar "
        f"{infection_rate}% ({infected_cases} dari {top_subak['total_kasus']} sampel, "
        f"rata-rata luas gejala {top_subak['rata_rata_bercak']}%). "
        f"Temuan terbanyak berupa {dominant_name} ({dominant_count} sampel). {action_note}"
    )

    return {
        "wilayah_prioritas": top_subak["wilayah_subak"],
        "jumlah_terinfeksi": infected_cases,
        "total_sampel_wilayah": top_subak["total_kasus"],
        "persentase_terinfeksi": infection_rate,
        "penyakit_dominan": dominant_name,
        "jumlah_penyakit_dominan": dominant_count,
        "rata_rata_bercak": top_subak["rata_rata_bercak"],
        "tingkat_urgensi": urgency_label,
        "pesan_rekomendasi": advisory_text,
    }


def _format_kpi_summary(raw_kpi: Dict[str, Any]) -> Dict[str, Any]:
    total_samples = raw_kpi.get("total_pemeriksaan", 0)
    total_infected = raw_kpi.get("total_terinfeksi", 0)
    infected_ratio = (
        round((total_infected / total_samples) * 100.0, 2) if total_samples > 0 else 0.0
    )

    return {
        "total_pemeriksaan": total_samples,
        "total_terinfeksi": total_infected,
        "persentase_terinfeksi": infected_ratio,
        "rata_rata_keyakinan": round(raw_kpi.get("rata_rata_keyakinan", 0.0) or 0.0, 2),
        "rata_rata_bercak": round(raw_kpi.get("rata_rata_bercak", 0.0) or 0.0, 2),
        "total_healthy": raw_kpi.get("total_healthy", 0),
        "total_leaf_curl": raw_kpi.get("total_leaf_curl", 0),
        "total_leaf_spot": raw_kpi.get("total_leaf_spot", 0),
        "total_whitefly": raw_kpi.get("total_whitefly", 0),
        "total_yellowish": raw_kpi.get("total_yellowish", 0),
    }


def get_dashboard_aggregation() -> Dict[str, Any]:
    """Menjalankan pipeline agregasi MongoDB untuk KPI, proporsi penyakit, sebaran wilayah, dan tren bulanan."""
    _, pred_col = get_collections()

    pipeline = _base_lookup_stages() + [
        {
            "$addFields": {
                "bulan": {"$substrBytes": ["$input_meta.tanggal_input", 0, 7]},
                "is_terinfeksi": {
                    "$cond": [{"$ne": ["$kelas_prediksi", "Chili___Healthy"]}, 1, 0]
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

    agg_rows = list(pred_col.aggregate(pipeline))
    if not agg_rows:
        return {
            "ringkasan_kpi": _empty_kpi_summary(),
            "total_per_penyakit": [],
            "distribusi_per_wilayah": [],
            "tren_bulanan": [],
            "rekomendasi_prioritas": None,
        }

    facets = agg_rows[0]
    kpi_raw = facets["ringkasan_kpi"][0] if facets["ringkasan_kpi"] else {}
    subak_rows = facets["distribusi_per_wilayah"]
    priority_advisory = _build_priority_advisory(subak_rows[0]) if subak_rows else None

    return {
        "ringkasan_kpi": _format_kpi_summary(kpi_raw),
        "total_per_penyakit": facets["total_per_penyakit"],
        "distribusi_per_wilayah": subak_rows,
        "tren_bulanan": facets["tren_bulanan"],
        "rekomendasi_prioritas": priority_advisory,
    }


if __name__ == "__main__":
    db_status = init_db(auto_seed=True)
    print("Status koneksi MongoDB:", db_status)
    dashboard = get_dashboard_aggregation()
    print("Ringkasan KPI:", dashboard["ringkasan_kpi"])
    print("Prioritas Subak:", dashboard["rekomendasi_prioritas"])
