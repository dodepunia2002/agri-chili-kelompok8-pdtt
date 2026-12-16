"""REST API FastAPI Agri Chili untuk segmentasi HSV, klasifikasi penyakit daun cabai, dan penyimpanan MongoDB."""

from __future__ import annotations

import base64
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from datetime import date
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import joblib
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from skimage.feature import graycomatrix, graycoprops, hog

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from database import (
    CANONICAL_CLASSES,
    PENYAKIT_INFO,
    delete_prediction_record,
    get_client,
    get_dashboard_aggregation,
    get_records,
    init_db,
    save_prediction_record,
)

BASE_DIR = Path(__file__).resolve().parent
LOG_FILE = os.getenv("API_LOG_FILE", "api_server.log")


def _configure_api_logger(log_path: str) -> logging.Logger:
    api_log = logging.getLogger("pdtt_cabai_api")
    api_log.setLevel(logging.INFO)
    api_log.propagate = False

    if not api_log.handlers:
        log_fmt = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        rotating_file = RotatingFileHandler(
            log_path,
            maxBytes=10 * 1024 * 1024,
            backupCount=7,
            encoding="utf-8",
        )
        rotating_file.setFormatter(log_fmt)

        stream_out = logging.StreamHandler()
        stream_out.setFormatter(log_fmt)

        api_log.addHandler(rotating_file)
        api_log.addHandler(stream_out)
    return api_log


logger = _configure_api_logger(LOG_FILE)


def _resolve_model_dir() -> Path:
    raw_dir = os.getenv("MODEL_DIR", "").strip()
    if not raw_dir:
        return BASE_DIR
    candidate = Path(raw_dir)
    return candidate if candidate.is_absolute() else (BASE_DIR / candidate).resolve()


MODEL_DIR = _resolve_model_dir()
CNN_MODEL_PATH = MODEL_DIR / "model_cnn_cabai.keras"
SVM_MODEL_PATH = MODEL_DIR / "model_svm_cabai.pkl"
SCALER_PATH = MODEL_DIR / "scaler_svm.pkl"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"

ALLOWED_MIME_TYPES = {"image/jpeg", "image/png"}
MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024
DEFAULT_CLASS_NAMES = list(CANONICAL_CLASSES)

# Parameter HSV disamakan dengan notebook pelatihan agar hasil segmentasi konsisten
_HSV_LEAF_BOUNDS = (
    np.array([10, 20, 20], dtype=np.uint8),
    np.array([95, 255, 255], dtype=np.uint8),
)
_HSV_LESION_BOUNDS = (
    np.array([10, 30, 20], dtype=np.uint8),
    np.array([34, 255, 245], dtype=np.uint8),
)
_GLCM_PROPERTIES: Tuple[str, ...] = (
    "contrast",
    "dissimilarity",
    "homogeneity",
    "energy",
    "correlation",
)

MODEL_STATE: Dict[str, Any] = {
    "cnn_model": None,
    "svm_model": None,
    "scaler_svm": None,
    "class_names": list(DEFAULT_CLASS_NAMES),
    "db_ready": False,
}


def segment_infected_area(
    image_bgr: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Memisahkan bidang daun dan area gejala memakai ambang HSV serta morfologi, lalu membuat overlay merah."""
    leaf_hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    leaf_mask = cv2.inRange(leaf_hsv, _HSV_LEAF_BOUNDS[0], _HSV_LEAF_BOUNDS[1])
    leaf_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_CLOSE, leaf_kernel, iterations=2)
    leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_OPEN, leaf_kernel, iterations=1)

    lesion_mask = cv2.inRange(leaf_hsv, _HSV_LESION_BOUNDS[0], _HSV_LESION_BOUNDS[1])
    lesion_mask = cv2.bitwise_and(lesion_mask, leaf_mask)
    lesion_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    lesion_mask = cv2.morphologyEx(lesion_mask, cv2.MORPH_OPEN, lesion_kernel, iterations=1)
    lesion_mask = cv2.morphologyEx(lesion_mask, cv2.MORPH_CLOSE, lesion_kernel, iterations=1)

    total_leaf_px = int(np.count_nonzero(leaf_mask))
    total_lesion_px = int(np.count_nonzero(lesion_mask))
    lesion_ratio = (
        round((total_lesion_px / total_leaf_px) * 100.0, 2) if total_leaf_px > 0 else 0.0
    )

    overlay_bgr = image_bgr.copy()
    has_lesion = lesion_mask > 0
    if np.any(has_lesion):
        tint_layer = np.zeros_like(image_bgr, dtype=np.uint8)
        tint_layer[:, :] = (0, 0, 255)
        blended_img = cv2.addWeighted(image_bgr, 0.45, tint_layer, 0.55, 0)
        overlay_bgr[has_lesion] = blended_img[has_lesion]
        contours, _ = cv2.findContours(
            lesion_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(overlay_bgr, contours, -1, (0, 0, 220), 1)

    return overlay_bgr, leaf_mask, lesion_mask, lesion_ratio


def _channel_color_stats(
    color_img: np.ndarray, channel_ranges: Sequence[List[int]]
) -> List[float]:
    stats: List[float] = []
    for ch_idx, value_range in enumerate(channel_ranges):
        channel_slice = color_img[:, :, ch_idx]
        stats.append(float(np.mean(channel_slice)))
        stats.append(float(np.std(channel_slice)))

        raw_hist = cv2.calcHist([color_img], [ch_idx], None, [16], value_range).flatten()
        total_mass = float(np.sum(raw_hist))
        norm_hist = raw_hist / total_mass if total_mass > 0 else raw_hist
        stats.extend(norm_hist.astype(float).tolist())
    return stats


def _extract_color_features_108(img_resized_128: np.ndarray) -> List[float]:
    """Menghitung 108 fitur warna gabungan RGB (54) dan HSV (54) dari citra 128x128."""
    rgb_img = cv2.cvtColor(img_resized_128, cv2.COLOR_BGR2RGB)
    hsv_img = cv2.cvtColor(img_resized_128, cv2.COLOR_BGR2HSV)

    rgb_feats = _channel_color_stats(rgb_img, ([0, 256], [0, 256], [0, 256]))
    hsv_feats = _channel_color_stats(hsv_img, ([0, 180], [0, 256], [0, 256]))
    return rgb_feats + hsv_feats


def extract_features(image_bgr: np.ndarray) -> np.ndarray:
    """Mengekstrak 113 fitur citra: warna RGB/HSV (108) ditambah tekstur GLCM 32-level (5)."""
    leaf_128 = cv2.resize(image_bgr, (128, 128), interpolation=cv2.INTER_AREA)
    feature_values = _extract_color_features_108(leaf_128)

    # Kuantisasi 256 -> 32 level menjaga matriks GLCM tetap ringkas dan stabil
    gray_quantized = (cv2.cvtColor(leaf_128, cv2.COLOR_BGR2GRAY) // 8).astype(np.uint8)
    glcm_matrix = graycomatrix(
        gray_quantized,
        distances=[1, 2],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=32,
        symmetric=True,
        normed=True,
    )
    for metric_name in _GLCM_PROPERTIES:
        feature_values.append(float(np.mean(graycoprops(glcm_matrix, metric_name))))

    return np.array(feature_values, dtype=np.float32)


def extract_features_hog_color(image_bgr: np.ndarray) -> np.ndarray:
    """Mengekstrak 432 fitur citra: warna RGB/HSV pada 128x128 (108) dan HOG pada 64x64 (324)."""
    leaf_128 = cv2.resize(image_bgr, (128, 128), interpolation=cv2.INTER_AREA)
    color_vector = _extract_color_features_108(leaf_128)

    gray_64 = cv2.cvtColor(
        cv2.resize(image_bgr, (64, 64), interpolation=cv2.INTER_AREA),
        cv2.COLOR_BGR2GRAY,
    )
    hog_vector = hog(
        gray_64,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )
    return np.concatenate(
        [np.array(color_vector, dtype=np.float32), hog_vector.astype(np.float32)]
    )


def _encode_image_to_base64(image_bgr: np.ndarray) -> str:
    encoded_ok, png_buffer = cv2.imencode(".png", image_bgr)
    if not encoded_ok:
        raise RuntimeError("Proses konversi hasil segmentasi ke PNG gagal.")
    return base64.b64encode(png_buffer.tobytes()).decode("utf-8")


def _load_startup_artifacts() -> None:
    if CLASS_NAMES_PATH.exists():
        try:
            with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as handle:
                MODEL_STATE["class_names"] = json.load(handle)
            logger.info("Daftar kelas dimuat: %s", MODEL_STATE["class_names"])
        except Exception as exc:
            logger.error("Gagal membaca %s: %s", CLASS_NAMES_PATH, exc)
            MODEL_STATE["class_names"] = list(DEFAULT_CLASS_NAMES)
    else:
        logger.warning(
            "Berkas %s tidak ditemukan; memakai urutan kelas bawaan.",
            CLASS_NAMES_PATH,
        )
        MODEL_STATE["class_names"] = list(DEFAULT_CLASS_NAMES)

    if CNN_MODEL_PATH.exists():
        try:
            import tensorflow as tf

            MODEL_STATE["cnn_model"] = tf.keras.models.load_model(str(CNN_MODEL_PATH))
            logger.info("Model CNN aktif dari %s", CNN_MODEL_PATH)
        except Exception as exc:
            logger.error("Gagal memuat model CNN: %s", exc)
    else:
        logger.warning("Artefak CNN belum tersedia di %s", CNN_MODEL_PATH)

    if SVM_MODEL_PATH.exists() and SCALER_PATH.exists():
        try:
            MODEL_STATE["svm_model"] = joblib.load(str(SVM_MODEL_PATH))
            MODEL_STATE["scaler_svm"] = joblib.load(str(SCALER_PATH))
            feature_dim = getattr(MODEL_STATE["scaler_svm"], "n_features_in_", 113)
            logger.info("Model SVM dan scaler aktif (dimensi=%s).", feature_dim)
        except Exception as exc:
            logger.error("Gagal memuat model SVM/scaler: %s", exc)
    else:
        logger.warning(
            "Artefak SVM (%s) atau scaler (%s) belum tersedia.",
            SVM_MODEL_PATH,
            SCALER_PATH,
        )

    try:
        db_summary = init_db(auto_seed=True)
        MODEL_STATE["db_ready"] = True
        logger.info("Koneksi MongoDB siap: %s", db_summary)
    except Exception as exc:
        MODEL_STATE["db_ready"] = False
        logger.error("Koneksi MongoDB gagal saat startup: %s", exc)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _load_startup_artifacts()
    yield
    logger.info("Server FastAPI Agri Chili dihentikan.")


app = FastAPI(
    title="API Agri Chili: Deteksi Penyakit Daun Cabai Subak Bali (PDTT Kasus 5)",
    description=(
        "REST API FastAPI untuk segmentasi gejala daun cabai (HSV), "
        "klasifikasi 5 kelas memakai CNN MobileNetV2 atau SVM, "
        "serta penyimpanan dan agregasi data pada MongoDB."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def _parse_allowed_origins() -> List[str]:
    raw_origins = os.getenv("ALLOWED_ORIGINS", "*").strip()
    if not raw_origins or raw_origins == "*":
        return ["*"]
    return [origin.strip() for origin in raw_origins.split(",") if origin.strip()]


ALLOWED_ORIGINS: List[str] = _parse_allowed_origins()

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=ALLOWED_ORIGINS != ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    field_errors = [
        {
            "field": " -> ".join(str(part) for part in item.get("loc", [])),
            "message": item.get("msg", "Input tidak sesuai"),
        }
        for item in exc.errors()
    ]
    logger.warning(
        "Validasi permintaan ditolak | method=%s | endpoint=%s | errors=%s",
        request.method,
        request.url.path,
        field_errors,
    )
    return JSONResponse(
        status_code=422,
        content={
            "status": "error",
            "detail": "Parameter permintaan belum lengkap atau formatnya tidak cocok.",
            "errors": field_errors,
        },
    )


@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    started_at = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 2)

    logger.info(
        "method=%s | endpoint=%s | status_code=%d | durasi_proses_ms=%.2f",
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
    )
    response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
    return response


def _decode_validated_image(content_type: Optional[str], raw_bytes: bytes) -> np.ndarray:
    if content_type not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Format file tidak didukung ('{content_type}'). "
                "Unggah gambar berformat image/jpeg atau image/png."
            ),
        )

    byte_count = len(raw_bytes)
    if byte_count == 0:
        raise HTTPException(status_code=400, detail="Berkas gambar kosong (0 byte).")

    if byte_count > MAX_FILE_SIZE_BYTES:
        size_mb = round(byte_count / (1024 * 1024), 2)
        raise HTTPException(
            status_code=400,
            detail=f"Ukuran berkas {size_mb} MB melewati batas maksimal 5 MB.",
        )

    byte_buffer = np.frombuffer(raw_bytes, np.uint8)
    decoded_bgr = cv2.imdecode(byte_buffer, cv2.IMREAD_COLOR)
    if decoded_bgr is None:
        raise HTTPException(
            status_code=400,
            detail="Berkas tidak bisa didekode sebagai gambar JPEG/PNG (corrupt atau bukan foto).",
        )
    return decoded_bgr


def _validate_predict_form(
    model_type: str, wilayah_subak: str, tanggal: str
) -> Tuple[str, str, str]:
    chosen_model = model_type.strip().lower()
    if chosen_model not in {"cnn", "svm"}:
        raise HTTPException(
            status_code=400,
            detail="Nilai model_type harus 'cnn' atau 'svm'.",
        )

    subak_clean = wilayah_subak.strip()
    if not subak_clean:
        raise HTTPException(
            status_code=400,
            detail="Kolom wilayah_subak wajib diisi.",
        )

    date_clean = tanggal.strip()
    try:
        date.fromisoformat(date_clean)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail="Format tanggal tidak valid. Pakai pola YYYY-MM-DD (misal 2026-12-13).",
        ) from exc

    return chosen_model, subak_clean, date_clean


def _run_model_inference(
    image_bgr: np.ndarray, chosen_model: str
) -> Tuple[np.ndarray, str, float]:
    infer_t0 = time.perf_counter()

    if chosen_model == "cnn":
        cnn_model = MODEL_STATE["cnn_model"]
        if cnn_model is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    f"Model CNN ({CNN_MODEL_PATH.name}) belum ditemukan di server. "
                    "Salin file hasil ekspor Colab ke folder proyek lalu mulai ulang API."
                ),
            )
        # Rescaling [-1, 1] sudah tertanam di layer input model MobileNetV2
        rgb_224 = cv2.resize(
            cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB),
            (224, 224),
            interpolation=cv2.INTER_AREA,
        )
        batch_tensor = np.expand_dims(rgb_224.astype(np.float32), axis=0)
        class_probs = cnn_model.predict(batch_tensor, verbose=0)[0]
        algo_label = "CNN MobileNetV2"
    else:
        svm_model = MODEL_STATE["svm_model"]
        svm_scaler = MODEL_STATE["scaler_svm"]
        if svm_model is None or svm_scaler is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    f"Model SVM ({SVM_MODEL_PATH.name}) atau scaler ({SCALER_PATH.name}) "
                    "belum ditemukan di server."
                ),
            )
        expected_features = int(getattr(svm_scaler, "n_features_in_", 113))
        if expected_features == 432:
            raw_vector = extract_features_hog_color(image_bgr).reshape(1, -1)
            algo_label = "SVM HOG+Warna"
        else:
            raw_vector = extract_features(image_bgr).reshape(1, -1)
            algo_label = "SVM Warna+Tekstur"

        scaled_vector = svm_scaler.transform(raw_vector)
        class_probs = svm_model.predict_proba(scaled_vector)[0]

    infer_duration_ms = round((time.perf_counter() - infer_t0) * 1000.0, 2)
    return class_probs, algo_label, infer_duration_ms


def _ping_mongodb() -> bool:
    try:
        get_client().admin.command("ping")
        MODEL_STATE["db_ready"] = True
        return True
    except Exception:
        MODEL_STATE["db_ready"] = False
        return False


@app.get("/", tags=["Health"])
def health_check() -> Dict[str, Any]:
    db_alive = _ping_mongodb()
    return {
        "status": "ok",
        "service": "Agri Chili - PDTT Kasus 5 Deteksi Penyakit Daun Cabai Bali",
        "cnn_loaded": MODEL_STATE["cnn_model"] is not None,
        "svm_loaded": MODEL_STATE["svm_model"] is not None
        and MODEL_STATE["scaler_svm"] is not None,
        "mongodb_ready": db_alive,
        "class_names": MODEL_STATE["class_names"],
    }


@app.post("/api/predict", tags=["Prediksi"])
async def predict_disease(
    file: UploadFile = File(..., description="Foto daun cabai (JPG/PNG, maks 5 MB)"),
    wilayah_subak: str = Form(..., description="Nama wilayah subak atau kelompok tani"),
    tanggal: str = Form(
        default_factory=lambda: date.today().isoformat(),
        description="Tanggal pemeriksaan berformat YYYY-MM-DD",
    ),
    model_type: str = Form("cnn", description="Model klasifikasi: 'cnn' atau 'svm'"),
) -> Dict[str, Any]:
    raw_bytes = await file.read()
    leaf_bgr = _decode_validated_image(file.content_type, raw_bytes)
    chosen_model, subak_clean, date_clean = _validate_predict_form(
        model_type, wilayah_subak, tanggal
    )

    img_h, img_w = leaf_bgr.shape[:2]
    resolution_text = f"{img_w}x{img_h}"
    file_size_kb = round(len(raw_bytes) / 1024.0, 2)
    upload_name = file.filename or "upload_daun_cabai.jpg"
    class_list: List[str] = MODEL_STATE["class_names"]

    overlay_bgr, _, _, lesion_pct = segment_infected_area(leaf_bgr)
    overlay_b64 = _encode_image_to_base64(overlay_bgr)

    class_probs, algo_label, infer_ms = _run_model_inference(leaf_bgr, chosen_model)

    top_idx = int(np.argmax(class_probs))
    predicted_class = class_list[top_idx]
    confidence_pct = round(float(class_probs[top_idx]) * 100.0, 2)

    disease_detail = PENYAKIT_INFO.get(
        predicted_class,
        {
            "nama_penyakit": predicted_class,
            "rekomendasi": [
                "Konsultasikan gejala daun dengan petugas penyuluh pertanian lapangan setempat."
            ],
        },
    )
    disease_label = disease_detail["nama_penyakit"]
    action_steps = disease_detail["rekomendasi"]

    class_prob_map = {
        PENYAKIT_INFO.get(cls_key, {}).get("nama_penyakit", cls_key): round(
            float(class_probs[idx]) * 100.0, 2
        )
        for idx, cls_key in enumerate(class_list)
    }

    try:
        persisted_ids = save_prediction_record(
            nama_file=upload_name,
            wilayah_subak=subak_clean,
            tanggal_input=date_clean,
            resolusi_asli=resolution_text,
            ukuran_kb=file_size_kb,
            algoritma_model=algo_label,
            kelas_prediksi=predicted_class,
            nama_penyakit=disease_label,
            skor_keyakinan=confidence_pct,
            persentase_bercak=lesion_pct,
            rekomendasi_penanganan=action_steps,
        )
    except Exception as exc:
        logger.error("Penyimpanan prediksi ke MongoDB gagal: %s", exc)
        raise HTTPException(
            status_code=500,
            detail=f"Inferensi selesai, namun penyimpanan ke MongoDB gagal: {exc}",
        ) from exc

    return {
        "status": "success",
        "input_id": persisted_ids["input_id"],
        "prediction_id": persisted_ids["prediction_id"],
        "nama_file": upload_name,
        "wilayah_subak": subak_clean,
        "tanggal_input": date_clean,
        "resolusi_asli": resolution_text,
        "ukuran_kb": file_size_kb,
        "algoritma_model": algo_label,
        "kelas_prediksi": predicted_class,
        "nama_penyakit": disease_label,
        "skor_keyakinan": confidence_pct,
        "persentase_bercak": lesion_pct,
        "waktu_inferensi_ms": infer_ms,
        "probabilitas_kelas": class_prob_map,
        "rekomendasi_penanganan": action_steps,
        "segmented_image_base64": overlay_b64,
    }


@app.get("/api/records", tags=["Riwayat Data"])
def fetch_records(
    wilayah: Optional[str] = Query(None, description="Filter wilayah subak"),
    penyakit: Optional[str] = Query(None, description="Filter kelas atau nama penyakit"),
    limit: int = Query(50, ge=1, le=500, description="Batas jumlah baris data"),
) -> Dict[str, Any]:
    try:
        rows = get_records(wilayah=wilayah, penyakit=penyakit, limit=limit)
        return {
            "status": "success",
            "total": len(rows),
            "filters": {"wilayah": wilayah, "penyakit": penyakit, "limit": limit},
            "data": rows,
        }
    except Exception as exc:
        logger.error("Pengambilan riwayat MongoDB gagal: %s", exc)
        raise HTTPException(
            status_code=500,
            detail=f"Gagal memuat riwayat pemeriksaan dari MongoDB: {exc}",
        ) from exc


@app.get("/api/statistics", tags=["Statistik & Agregasi"])
def fetch_statistics() -> Dict[str, Any]:
    try:
        agg_payload = get_dashboard_aggregation()
        return {"status": "success", **agg_payload}
    except Exception as exc:
        logger.error("Eksekusi pipeline agregasi MongoDB gagal: %s", exc)
        raise HTTPException(
            status_code=500,
            detail=f"Gagal menjalankan agregasi statistik MongoDB: {exc}",
        ) from exc


@app.delete("/api/records/{record_id}", tags=["Riwayat Data"])
def remove_record(record_id: str) -> Dict[str, Any]:
    try:
        removed = delete_prediction_record(record_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.error("Penghapusan dokumen '%s' gagal: %s", record_id, exc)
        raise HTTPException(
            status_code=500,
            detail=f"Gagal menghapus data pemeriksaan dari MongoDB: {exc}",
        ) from exc

    if removed is None:
        raise HTTPException(
            status_code=404,
            detail=f"Data pemeriksaan ber-id '{record_id}' tidak ditemukan.",
        )

    return {
        "status": "success",
        "message": "Data pemeriksaan berhasil dihapus.",
        **removed,
    }
