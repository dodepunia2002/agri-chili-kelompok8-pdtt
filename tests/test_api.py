"""
tests/test_api.py: Suite Pengujian Otomatis REST API & Ekstraksi Fitur Agri Chili
Menguji endpoint GET /, POST /api/predict (valid & invalid), GET /api/records,
GET /api/statistics, DELETE /api/records/{record_id}, fitur 113-D & 432-D,
serta segmentasi HSV.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import api  # noqa: E402


def _make_dummy_chili_leaf_png_bytes(width: int = 256, height: int = 256) -> bytes:
    """Membuat citra daun cabai sintetis (hijau dengan bercak cokelat/kuning) berformat PNG."""
    img = np.full((height, width, 3), (210, 210, 210), dtype=np.uint8)
    cv2.ellipse(img, (width // 2, height // 2), (55, 95), 0, 0, 360, (45, 145, 55), -1)  # Daun hijau
    cv2.circle(img, (width // 2 - 12, height // 2 + 8), 22, (30, 120, 170), -1)  # Bercak kuning/cokelat
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_extract_features_shape_and_finite():
    """Memastikan ekstraksi fitur RGB/HSV + GLCM menghasilkan tepat 113 fitur numerik."""
    img = np.full((256, 256, 3), (50, 140, 60), dtype=np.uint8)
    feat = api.extract_features(img)
    assert feat.shape == (113,)
    assert feat.dtype == np.float32
    assert np.all(np.isfinite(feat))


def test_extract_features_hog_color_shape_and_finite():
    """Memastikan ekstraksi fitur HOG + Warna menghasilkan tepat 432 fitur numerik."""
    img = np.full((256, 256, 3), (50, 140, 60), dtype=np.uint8)
    feat = api.extract_features_hog_color(img)
    assert feat.shape == (432,)
    assert feat.dtype == np.float32
    assert np.all(np.isfinite(feat))


def test_segment_infected_area_output():
    """Memastikan segmentasi HSV mengembalikan overlay BGR, mask daun, mask gejala, dan persentase valid."""
    png_bytes = _make_dummy_chili_leaf_png_bytes()
    img = cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_COLOR)
    overlay, leaf_mask, infected_mask, pct = api.segment_infected_area(img)
    assert overlay.shape == img.shape
    assert leaf_mask.shape == img.shape[:2]
    assert infected_mask.shape == img.shape[:2]
    assert 0.0 <= pct <= 100.0
    assert pct > 0.0  # Ada bercak sintetis pada daun uji


@pytest.fixture(scope="module")
def client():
    with TestClient(api.app) as test_client:
        yield test_client


def test_health_check(client: TestClient):
    resp = client.get("/")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "cnn_loaded" in body
    assert "svm_loaded" in body
    assert "mongodb_ready" in body
    assert len(body["class_names"]) == 5
    assert "X-Process-Time-Ms" in resp.headers


def test_predict_rejects_invalid_mime_type(client: TestClient):
    resp = client.post(
        "/api/predict",
        files={"file": ("catatan.txt", b"bukan gambar", "text/plain")},
        data={"wilayah_subak": "Subak Kintamani", "tanggal": "2026-12-13", "model_type": "svm"},
    )
    assert resp.status_code == 400
    assert "Format file tidak didukung" in resp.json()["detail"]


def test_predict_rejects_empty_file(client: TestClient):
    resp = client.post(
        "/api/predict",
        files={"file": ("kosong.png", b"", "image/png")},
        data={"wilayah_subak": "Subak Kintamani", "tanggal": "2026-12-13", "model_type": "svm"},
    )
    assert resp.status_code == 400
    assert "kosong" in resp.json()["detail"].lower()


def test_predict_rejects_oversized_file(client: TestClient):
    oversized = b"\x00" * (api.MAX_FILE_SIZE_BYTES + 1024)
    resp = client.post(
        "/api/predict",
        files={"file": ("besar.jpg", oversized, "image/jpeg")},
        data={"wilayah_subak": "Subak Baturiti", "tanggal": "2026-12-13", "model_type": "cnn"},
    )
    assert resp.status_code == 400
    assert "5 MB" in resp.json()["detail"]


def test_predict_rejects_corrupt_image(client: TestClient):
    resp = client.post(
        "/api/predict",
        files={"file": ("rusak.jpg", b"not-a-real-jpeg-binary", "image/jpeg")},
        data={"wilayah_subak": "Subak Baturiti", "tanggal": "2026-12-13", "model_type": "svm"},
    )
    assert resp.status_code == 400
    assert "corrupt" in resp.json()["detail"].lower()


def test_predict_rejects_invalid_date_format(client: TestClient):
    png_bytes = _make_dummy_chili_leaf_png_bytes()
    resp = client.post(
        "/api/predict",
        files={"file": ("daun.png", png_bytes, "image/png")},
        data={"wilayah_subak": "Subak Pelaga", "tanggal": "13-12-2026", "model_type": "svm"},
    )
    assert resp.status_code == 400
    assert "Format tanggal tidak valid" in resp.json()["detail"]


def test_predict_rejects_invalid_model_type(client: TestClient):
    png_bytes = _make_dummy_chili_leaf_png_bytes()
    resp = client.post(
        "/api/predict",
        files={"file": ("daun.png", png_bytes, "image/png")},
        data={"wilayah_subak": "Subak Petang", "tanggal": "2026-12-13", "model_type": "yolo"},
    )
    assert resp.status_code == 400
    assert "model_type" in resp.json()["detail"]


def test_predict_rejects_empty_wilayah(client: TestClient):
    png_bytes = _make_dummy_chili_leaf_png_bytes()
    resp = client.post(
        "/api/predict",
        files={"file": ("daun.png", png_bytes, "image/png")},
        data={"wilayah_subak": "   ", "tanggal": "2026-12-13", "model_type": "svm"},
    )
    assert resp.status_code == 400
    assert "wilayah_subak" in resp.json()["detail"]


def test_predict_rejects_missing_required_fields(client: TestClient):
    resp = client.post("/api/predict", data={"model_type": "cnn"})
    assert resp.status_code == 422
    body = resp.json()
    assert body["status"] == "error"
    assert "errors" in body


def test_predict_svm_and_cnn_mocked(client: TestClient):
    """Menguji POST /api/predict (CNN & SVM) dengan mock penyimpanan DB dan fallback mock model."""
    png_bytes = _make_dummy_chili_leaf_png_bytes()
    fake_ids = {
        "input_id": "650000000000000000000001",
        "prediction_id": "650000000000000000000002",
    }

    fake_probs = np.array([[0.05, 0.72, 0.10, 0.08, 0.05]], dtype=np.float32)

    mock_cnn = MagicMock()
    mock_cnn.predict.return_value = fake_probs

    mock_svm = MagicMock()
    mock_svm.predict_proba.return_value = fake_probs

    mock_scaler = MagicMock()
    mock_scaler.n_features_in_ = 113
    mock_scaler.transform.side_effect = lambda x: x

    patched_state = {
        **api.MODEL_STATE,
        "cnn_model": api.MODEL_STATE["cnn_model"] or mock_cnn,
        "svm_model": api.MODEL_STATE["svm_model"] or mock_svm,
        "scaler_svm": api.MODEL_STATE["scaler_svm"] or mock_scaler,
    }

    with patch.dict(api.MODEL_STATE, patched_state), patch(
        "api.save_prediction_record", return_value=fake_ids
    ):
        for model_choice in ("svm", "cnn"):
            resp = client.post(
                "/api/predict",
                files={"file": ("daun_cabai_uji.png", png_bytes, "image/png")},
                data={
                    "wilayah_subak": "Subak Kintamani",
                    "tanggal": "2026-12-13",
                    "model_type": model_choice,
                },
            )
            assert resp.status_code == 200, resp.text
            body = resp.json()
            assert body["status"] == "success"
            assert body["wilayah_subak"] == "Subak Kintamani"
            assert 0.0 <= body["skor_keyakinan"] <= 100.0
            assert 0.0 <= body["persentase_bercak"] <= 100.0
            assert len(body["probabilitas_kelas"]) == 5
            assert len(body["rekomendasi_penanganan"]) >= 1
            assert len(body["segmented_image_base64"]) > 100


def test_records_endpoint(client: TestClient):
    sample_records = [
        {
            "_id": "650000000000000000000010",
            "input_id": "650000000000000000000011",
            "nama_file": "sampel_cabai_001.jpg",
            "wilayah_subak": "Subak Kintamani",
            "tanggal_input": "2026-12-10",
            "algoritma_model": "CNN MobileNetV2",
            "kelas_prediksi": "Chili___Leaf_curl",
            "nama_penyakit": "Keriting Daun (Leaf Curl)",
            "skor_keyakinan": 94.5,
            "persentase_bercak": 24.3,
        }
    ]
    if api.MODEL_STATE["db_ready"]:
        resp = client.get("/api/records", params={"limit": 5})
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "success"
        assert isinstance(body["data"], list)
        assert len(body["data"]) <= 5

        # Karakter khusus regex pada filter penyakit tidak boleh memicu HTTP 500
        resp_regex = client.get("/api/records", params={"penyakit": "(Curl", "limit": 5})
        assert resp_regex.status_code == 200
        assert resp_regex.json()["status"] == "success"
    else:
        with patch("api.get_records", return_value=sample_records):
            resp = client.get("/api/records", params={"wilayah": "Subak Kintamani", "limit": 5})
            assert resp.status_code == 200
            body = resp.json()
            assert body["status"] == "success"
            assert body["total"] == 1


def test_statistics_endpoint(client: TestClient):
    sample_stats = {
        "ringkasan_kpi": {
            "total_pemeriksaan": 60,
            "total_terinfeksi": 42,
            "persentase_terinfeksi": 70.0,
            "rata_rata_keyakinan": 91.2,
            "rata_rata_bercak": 23.4,
            "total_healthy": 18,
            "total_leaf_curl": 14,
            "total_leaf_spot": 12,
            "total_whitefly": 9,
            "total_yellowish": 7,
        },
        "total_per_penyakit": [],
        "distribusi_per_wilayah": [],
        "tren_bulanan": [],
        "rekomendasi_prioritas": None,
    }
    if api.MODEL_STATE["db_ready"]:
        resp = client.get("/api/statistics")
        assert resp.status_code == 200
        body = resp.json()
    else:
        with patch("api.get_dashboard_aggregation", return_value=sample_stats):
            resp = client.get("/api/statistics")
            assert resp.status_code == 200
            body = resp.json()

    assert body["status"] == "success"
    assert "ringkasan_kpi" in body
    assert "total_per_penyakit" in body
    assert "distribusi_per_wilayah" in body
    assert "tren_bulanan" in body
    assert "rekomendasi_prioritas" in body


def test_delete_record_invalid_id(client: TestClient):
    resp = client.delete("/api/records/bukan-objectid-valid")
    assert resp.status_code == 400
    assert "ObjectId" in resp.json()["detail"]


def test_delete_record_not_found(client: TestClient):
    with patch("api.delete_prediction_record", return_value=None):
        resp = client.delete("/api/records/650000000000000000000099")
        assert resp.status_code == 404
        assert "tidak ditemukan" in resp.json()["detail"]


def test_delete_record_success(client: TestClient):
    fake_deleted = {
        "deleted_prediction_id": "650000000000000000000088",
        "deleted_input_id": "650000000000000000000087",
    }
    with patch("api.delete_prediction_record", return_value=fake_deleted):
        resp = client.delete("/api/records/650000000000000000000088")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "success"
        assert body["deleted_prediction_id"] == fake_deleted["deleted_prediction_id"]
