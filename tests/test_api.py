"""Suite pengujian otomatis pytest untuk endpoint REST API, segmentasi HSV, dan ekstraksi fitur Agri Chili."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Tuple
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import api  # noqa: E402


def _build_leaf_png(width: int = 256, height: int = 256) -> bytes:
    """Menyusun gambar daun cabai sintetis berlatar abu dengan satu bercak kuning kecokelatan."""
    canvas = np.full((height, width, 3), (210, 210, 210), dtype=np.uint8)
    cv2.ellipse(canvas, (width // 2, height // 2), (55, 95), 0, 0, 360, (45, 145, 55), -1)
    cv2.circle(canvas, (width // 2 - 12, height // 2 + 8), 22, (30, 120, 170), -1)
    ok, png_buf = cv2.imencode(".png", canvas)
    assert ok
    return png_buf.tobytes()


def _post_predict(
    client: TestClient,
    *,
    filename: str = "daun_uji.png",
    content: bytes | None = None,
    mime_type: str = "image/png",
    wilayah: str = "Subak Kintamani",
    tanggal: str = "2026-12-13",
    model_type: str = "svm",
):
    raw_file = _build_leaf_png() if content is None else content
    return client.post(
        "/api/predict",
        files={"file": (filename, raw_file, mime_type)},
        data={
            "wilayah_subak": wilayah,
            "tanggal": tanggal,
            "model_type": model_type,
        },
    )


def _build_mock_models() -> Tuple[MagicMock, MagicMock, MagicMock]:
    sample_probs = np.array([[0.05, 0.72, 0.10, 0.08, 0.05]], dtype=np.float32)

    cnn_stub = MagicMock()
    cnn_stub.predict.return_value = sample_probs

    svm_stub = MagicMock()
    svm_stub.predict_proba.return_value = sample_probs

    scaler_stub = MagicMock()
    scaler_stub.n_features_in_ = 113
    scaler_stub.transform.side_effect = lambda matrix: matrix

    return cnn_stub, svm_stub, scaler_stub


def test_extract_features_shape_and_finite():
    """Ekstraksi fitur warna RGB/HSV dan GLCM harus menghasilkan vektor 113-D float32."""
    leaf_bgr = np.full((256, 256, 3), (50, 140, 60), dtype=np.uint8)
    vector = api.extract_features(leaf_bgr)
    assert vector.shape == (113,)
    assert vector.dtype == np.float32
    assert np.all(np.isfinite(vector))


def test_extract_features_hog_color_shape_and_finite():
    """Ekstraksi fitur gabungan HOG dan warna harus menghasilkan vektor 432-D float32."""
    leaf_bgr = np.full((256, 256, 3), (50, 140, 60), dtype=np.uint8)
    vector = api.extract_features_hog_color(leaf_bgr)
    assert vector.shape == (432,)
    assert vector.dtype == np.float32
    assert np.all(np.isfinite(vector))


def test_segment_infected_area_output():
    """Segmentasi HSV pada citra daun bercak harus mengembalikan mask dan persentase valid."""
    leaf_bgr = cv2.imdecode(np.frombuffer(_build_leaf_png(), np.uint8), cv2.IMREAD_COLOR)
    overlay, leaf_mask, lesion_mask, lesion_pct = api.segment_infected_area(leaf_bgr)
    assert overlay.shape == leaf_bgr.shape
    assert leaf_mask.shape == leaf_bgr.shape[:2]
    assert lesion_mask.shape == leaf_bgr.shape[:2]
    assert 0.0 < lesion_pct <= 100.0


@pytest.fixture(scope="module")
def client():
    with TestClient(api.app) as test_client:
        yield test_client


def test_health_check(client: TestClient):
    api_resp = client.get("/")
    assert api_resp.status_code == 200
    payload = api_resp.json()
    assert payload["status"] == "ok"
    assert {"cnn_loaded", "svm_loaded", "mongodb_ready"}.issubset(payload)
    assert len(payload["class_names"]) == 5
    assert "X-Process-Time-Ms" in api_resp.headers


def test_predict_rejects_invalid_mime_type(client: TestClient):
    api_resp = _post_predict(
        client,
        filename="catatan.txt",
        content=b"bukan gambar",
        mime_type="text/plain",
    )
    assert api_resp.status_code == 400
    assert "Format file tidak didukung" in api_resp.json()["detail"]


def test_predict_rejects_empty_file(client: TestClient):
    api_resp = _post_predict(client, filename="kosong.png", content=b"")
    assert api_resp.status_code == 400
    assert "kosong" in api_resp.json()["detail"].lower()


def test_predict_rejects_oversized_file(client: TestClient):
    oversized_bytes = b"\x00" * (api.MAX_FILE_SIZE_BYTES + 1024)
    api_resp = _post_predict(
        client,
        filename="besar.jpg",
        content=oversized_bytes,
        mime_type="image/jpeg",
        wilayah="Subak Baturiti",
        model_type="cnn",
    )
    assert api_resp.status_code == 400
    assert "5 MB" in api_resp.json()["detail"]


def test_predict_rejects_corrupt_image(client: TestClient):
    api_resp = _post_predict(
        client,
        filename="rusak.jpg",
        content=b"not-a-real-jpeg-binary",
        mime_type="image/jpeg",
        wilayah="Subak Baturiti",
    )
    assert api_resp.status_code == 400
    assert "corrupt" in api_resp.json()["detail"].lower()


def test_predict_rejects_invalid_date_format(client: TestClient):
    api_resp = _post_predict(
        client,
        wilayah="Subak Pelaga",
        tanggal="13-12-2026",
    )
    assert api_resp.status_code == 400
    assert "Format tanggal tidak valid" in api_resp.json()["detail"]


def test_predict_rejects_invalid_model_type(client: TestClient):
    api_resp = _post_predict(
        client,
        wilayah="Subak Petang",
        model_type="yolo",
    )
    assert api_resp.status_code == 400
    assert "model_type" in api_resp.json()["detail"]


def test_predict_rejects_empty_wilayah(client: TestClient):
    api_resp = _post_predict(client, wilayah="   ")
    assert api_resp.status_code == 400
    assert "wilayah_subak" in api_resp.json()["detail"]


def test_predict_rejects_missing_required_fields(client: TestClient):
    api_resp = client.post("/api/predict", data={"model_type": "cnn"})
    assert api_resp.status_code == 422
    payload = api_resp.json()
    assert payload["status"] == "error"
    assert "errors" in payload


def test_predict_svm_and_cnn_mocked(client: TestClient):
    """Prediksi CNN dan SVM harus mengembalikan probabilitas, overlay Base64, dan ID MongoDB."""
    cnn_stub, svm_stub, scaler_stub = _build_mock_models()
    mock_ids = {
        "input_id": "650000000000000000000001",
        "prediction_id": "650000000000000000000002",
    }
    state_override = {
        **api.MODEL_STATE,
        "cnn_model": api.MODEL_STATE["cnn_model"] or cnn_stub,
        "svm_model": api.MODEL_STATE["svm_model"] or svm_stub,
        "scaler_svm": api.MODEL_STATE["scaler_svm"] or scaler_stub,
    }

    with patch.dict(api.MODEL_STATE, state_override), patch(
        "api.save_prediction_record", return_value=mock_ids
    ):
        for algo in ("svm", "cnn"):
            api_resp = _post_predict(
                client,
                filename="daun_cabai_uji.png",
                model_type=algo,
            )
            assert api_resp.status_code == 200, api_resp.text
            payload = api_resp.json()
            assert payload["status"] == "success"
            assert payload["wilayah_subak"] == "Subak Kintamani"
            assert 0.0 <= payload["skor_keyakinan"] <= 100.0
            assert 0.0 <= payload["persentase_bercak"] <= 100.0
            assert len(payload["probabilitas_kelas"]) == 5
            assert len(payload["rekomendasi_penanganan"]) >= 1
            assert len(payload["segmented_image_base64"]) > 100


def test_records_endpoint(client: TestClient):
    fallback_rows = [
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
        api_resp = client.get("/api/records", params={"limit": 5})
        assert api_resp.status_code == 200
        payload = api_resp.json()
        assert payload["status"] == "success"
        assert isinstance(payload["data"], list)
        assert len(payload["data"]) <= 5

        regex_resp = client.get("/api/records", params={"penyakit": "(Curl", "limit": 5})
        assert regex_resp.status_code == 200
        assert regex_resp.json()["status"] == "success"
    else:
        with patch("api.get_records", return_value=fallback_rows):
            api_resp = client.get(
                "/api/records", params={"wilayah": "Subak Kintamani", "limit": 5}
            )
            assert api_resp.status_code == 200
            payload = api_resp.json()
            assert payload["status"] == "success"
            assert payload["total"] == 1


def test_statistics_endpoint(client: TestClient):
    fallback_stats: Dict[str, Any] = {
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
        api_resp = client.get("/api/statistics")
    else:
        with patch("api.get_dashboard_aggregation", return_value=fallback_stats):
            api_resp = client.get("/api/statistics")

    assert api_resp.status_code == 200
    payload = api_resp.json()
    assert payload["status"] == "success"
    expected_keys = {
        "ringkasan_kpi",
        "total_per_penyakit",
        "distribusi_per_wilayah",
        "tren_bulanan",
        "rekomendasi_prioritas",
    }
    assert expected_keys.issubset(payload)


def test_delete_record_invalid_id(client: TestClient):
    api_resp = client.delete("/api/records/bukan-objectid-valid")
    assert api_resp.status_code == 400
    assert "ObjectId" in api_resp.json()["detail"]


def test_delete_record_not_found(client: TestClient):
    with patch("api.delete_prediction_record", return_value=None):
        api_resp = client.delete("/api/records/650000000000000000000099")
        assert api_resp.status_code == 404
        assert "tidak ditemukan" in api_resp.json()["detail"]


def test_delete_record_success(client: TestClient):
    deleted_pair = {
        "deleted_prediction_id": "650000000000000000000088",
        "deleted_input_id": "650000000000000000000087",
    }
    with patch("api.delete_prediction_record", return_value=deleted_pair):
        api_resp = client.delete("/api/records/650000000000000000000088")
        assert api_resp.status_code == 200
        payload = api_resp.json()
        assert payload["status"] == "success"
        assert payload["deleted_prediction_id"] == deleted_pair["deleted_prediction_id"]
