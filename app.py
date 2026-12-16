"""Antarmuka web dan dashboard pemantauan Agri Chili berbasis Streamlit yang berkomunikasi ke FastAPI via HTTP."""

from __future__ import annotations

import base64
import html
import io
import os
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from PIL import Image

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

st.set_page_config(
    page_title="Agri Chili: Pemantauan Penyakit Daun Cabai",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_BASE_URL: str = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")

WILAYAH_SUBAK_OPTIONS: List[str] = [
    "Subak Kintamani",
    "Subak Baturiti",
    "Subak Pelaga",
    "Subak Petang",
    "Kelompok Tani Pancasari",
]

MODEL_OPTIONS: Dict[str, str] = {
    "CNN MobileNetV2": "cnn",
    "SVM (Ekstraksi Fitur Citra)": "svm",
}

DISEASE_FILTER_OPTIONS: Dict[str, str] = {
    "Semua": "Semua",
    "Daun Sehat (Healthy)": "Chili___Healthy",
    "Keriting Daun (Leaf Curl)": "Chili___Leaf_curl",
    "Bercak Daun (Leaf Spot)": "Chili___Leaf_spot",
    "Hama Kutu Kebul (Whitefly)": "Chili___Whitefly",
    "Daun Menguning (Yellowish)": "Chili___Yellowish",
}

DISEASE_COLORS: Dict[str, str] = {
    "Daun Sehat (Healthy)": "#2F855A",
    "Keriting Daun (Leaf Curl)": "#C53030",
    "Bercak Daun (Leaf Spot)": "#C05621",
    "Hama Kutu Kebul (Whitefly)": "#2B6CB0",
    "Daun Menguning (Yellowish)": "#B7791F",
}

_REGION_CHART_LABELS: Dict[str, str] = {
    "leaf_curl": "Keriting Daun (Leaf Curl)",
    "leaf_spot": "Bercak Daun (Leaf Spot)",
    "whitefly": "Hama Kutu Kebul (Whitefly)",
    "yellowish": "Daun Menguning (Yellowish)",
    "healthy": "Daun Sehat (Healthy)",
}

_DISEASE_ALERT_COPY: Dict[str, Tuple[str, str]] = {
    "Chili___Leaf_curl": (
        "error",
        "Waspada tinggi: Keriting Daun (Leaf Curl) kerap terkait virus Gemini yang menyebar cepat melalui kutu kebul.",
    ),
    "Chili___Whitefly": (
        "warning",
        "Terdeteksi Hama Kutu Kebul (Whitefly): tekan populasi serangga vektor sebelum menularkan virus kuning.",
    ),
    "Chili___Leaf_spot": (
        "warning",
        "Terdeteksi Bercak Daun (Leaf Spot): bersihkan daun bawah bergejala dan semprot fungisida sesuai takaran.",
    ),
    "Chili___Yellowish": (
        "warning",
        "Terdeteksi Daun Menguning (Yellowish): periksa pH tanah, pasokan hara mikro, serta koloni kutu kebul di balik daun.",
    ),
    "Chili___Healthy": (
        "success",
        "Kondisi daun cabai terlihat sehat. Lanjutkan pemeriksaan berkala dan pemupukan rutin.",
    ),
}

_PAGE_STYLES = """
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1240px;
    }
    .page-header {
        border-bottom: 1px solid #D9E2DC;
        padding-bottom: 0.85rem;
        margin-bottom: 1.25rem;
    }
    .page-header h1 {
        font-size: 1.6rem;
        font-weight: 700;
        color: #1A2E22;
        margin: 0 0 0.25rem 0;
        line-height: 1.25;
    }
    .page-header p {
        font-size: 0.92rem;
        color: #4A5D52;
        margin: 0;
    }
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #DCE5DF;
        border-radius: 8px;
        padding: 0.9rem 1.05rem;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.8rem;
        font-weight: 600;
        color: #52655A;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.15rem;
        font-weight: 700;
        color: #1A2E22;
        white-space: normal;
        line-height: 1.25;
    }
    .sidebar-brand {
        padding-bottom: 0.75rem;
        margin-bottom: 0.75rem;
        border-bottom: 1px solid #D9E2DC;
    }
    .sidebar-brand h2 {
        margin: 0;
        font-size: 1.2rem;
        font-weight: 700;
        color: #1B4332;
    }
    .sidebar-brand p {
        margin: 0.2rem 0 0 0;
        font-size: 0.8rem;
        color: #4A5D52;
    }
    .status-box {
        background: #FFFFFF;
        border: 1px solid #DCE5DF;
        border-radius: 8px;
        padding: 0.75rem 0.85rem;
        margin-top: 0.9rem;
        font-size: 0.82rem;
    }
    .status-title {
        font-weight: 700;
        color: #1A2E22;
        margin-bottom: 0.45rem;
        font-size: 0.82rem;
    }
    .status-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0.26rem 0;
        border-bottom: 1px solid #EEF3F0;
        color: #334155;
    }
    .status-row:last-child {
        border-bottom: none;
    }
    .tag-ok {
        color: #166534;
        background: #E6F4EA;
        font-weight: 600;
        padding: 0.1rem 0.5rem;
        border-radius: 4px;
        font-size: 0.74rem;
    }
    .tag-warn {
        color: #92400E;
        background: #FEF3C7;
        font-weight: 600;
        padding: 0.1rem 0.5rem;
        border-radius: 4px;
        font-size: 0.74rem;
    }
    .tag-err {
        color: #991B1B;
        background: #FEE2E2;
        font-weight: 600;
        padding: 0.1rem 0.5rem;
        border-radius: 4px;
        font-size: 0.74rem;
    }
    .section-heading {
        font-size: 1rem;
        font-weight: 700;
        color: #1A2E22;
        margin: 0 0 0.7rem 0;
    }
    .priority-card {
        background: #FFFFFF;
        border: 1px solid #DCE5DF;
        border-radius: 8px;
        padding: 1rem 1.2rem;
        margin: 0.75rem 0 1.1rem 0;
    }
    .priority-high {
        border-left: 4px solid #C53030;
        background: #FFF9F9;
    }
    .priority-med {
        border-left: 4px solid #C05621;
        background: #FFFBF5;
    }
    .priority-low {
        border-left: 4px solid #2F855A;
        background: #F7FCF9;
    }
    .priority-head {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        align-items: center;
        font-weight: 700;
        font-size: 0.95rem;
        color: #1A2E22;
        margin-bottom: 0.4rem;
    }
    .priority-body {
        margin: 0;
        font-size: 0.89rem;
        line-height: 1.55;
        color: #374151;
    }
    .step-item {
        background: #F9FBFA;
        border: 1px solid #E2EAE5;
        border-radius: 6px;
        padding: 0.6rem 0.8rem;
        margin-bottom: 0.5rem;
        font-size: 0.88rem;
        line-height: 1.5;
        color: #1F2937;
    }
    .empty-box {
        border: 1px dashed #BFCFC5;
        border-radius: 8px;
        background: #FAFDFB;
        padding: 2.8rem 1.25rem;
        margin-bottom: 0.25rem;
        text-align: center;
        color: #5C7065;
        font-size: 0.88rem;
    }
    div.stButton > button[kind="primary"] {
        border-radius: 6px;
        font-weight: 600;
    }
</style>
"""

st.markdown(_PAGE_STYLES, unsafe_allow_html=True)


def check_api_health() -> Dict[str, Any]:
    """Mengecek ketersediaan server FastAPI, model, dan koneksi database."""
    try:
        resp = requests.get(f"{API_BASE_URL}/", timeout=5)
        if resp.status_code == 200:
            return {"online": True, **resp.json()}
        return {"online": False, "error": f"HTTP {resp.status_code}"}
    except requests.RequestException as exc:
        return {"online": False, "error": str(exc)}


def _status_badge(
    is_ready: bool,
    ready_label: str = "Aktif",
    down_label: str = "Terputus",
    is_warning: bool = False,
) -> str:
    if is_ready:
        return f'<span class="tag-ok">{ready_label}</span>'
    badge_cls = "tag-warn" if is_warning else "tag-err"
    return f'<span class="{badge_cls}">{down_label}</span>'


def _apply_chart_theme(figure, height: int = 330, show_legend: bool = True):
    figure.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="sans-serif", size=12, color="#1A2E22"),
        margin=dict(l=10, r=14, t=42 if show_legend else 14, b=10),
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            title_text="",
        ),
    )
    figure.update_xaxes(showgrid=False, linecolor="#DCE5DF")
    figure.update_yaxes(gridcolor="#E7EEE9", zerolinecolor="#DCE5DF")
    return figure


def _render_sidebar() -> str:
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <h2>Agri Chili</h2>
                <p>Pemantauan Penyakit Daun Cabai Subak Bali</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        selected_page = st.radio(
            "Navigasi",
            options=["Deteksi Penyakit Daun", "Dashboard Pemantauan"],
            index=0,
        )

        service_state = check_api_health()
        api_up = bool(service_state.get("online"))
        cnn_ready = bool(service_state.get("cnn_loaded"))
        svm_ready = bool(service_state.get("svm_loaded"))
        mongo_up = bool(service_state.get("mongodb_ready"))

        st.markdown(
            f"""
            <div class="status-box">
                <div class="status-title">Status Layanan</div>
                <div class="status-row"><span>REST API</span>{_status_badge(api_up, "Terhubung", "Terputus")}</div>
                <div class="status-row"><span>Model CNN</span>{_status_badge(cnn_ready, "Siap", "Belum Siap", is_warning=True)}</div>
                <div class="status-row"><span>Model SVM</span>{_status_badge(svm_ready, "Siap", "Belum Siap", is_warning=True)}</div>
                <div class="status-row"><span>MongoDB</span>{_status_badge(mongo_up, "Terhubung", "Terputus")}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.caption(f"Server: `{API_BASE_URL}`")
        if not api_up:
            st.caption(
                "Jalankan backend lebih dulu:\n`uvicorn api:app --host 127.0.0.1 --port 8000`"
            )
    return selected_page


def _submit_leaf_prediction(
    uploaded_file,
    selected_model_label: str,
    subak_region: str,
    check_date: Optional[date],
) -> None:
    model_key = MODEL_OPTIONS[selected_model_label]
    mime_type = uploaded_file.type or "image/jpeg"
    if mime_type == "image/jpg":
        mime_type = "image/jpeg"

    photo_bytes = uploaded_file.getvalue()
    effective_date = check_date if isinstance(check_date, date) else date.today()

    with st.spinner("Menjalankan segmentasi HSV dan klasifikasi lewat REST API..."):
        try:
            response = requests.post(
                f"{API_BASE_URL}/api/predict",
                files={"file": (uploaded_file.name, photo_bytes, mime_type)},
                data={
                    "wilayah_subak": subak_region,
                    "tanggal": effective_date.isoformat(),
                    "model_type": model_key,
                },
                timeout=60,
            )
        except requests.RequestException as exc:
            st.error(f"Koneksi ke server FastAPI gagal: {exc}")
            return

    if response.status_code != 200:
        try:
            detail_msg = response.json().get("detail", response.text)
        except ValueError:
            detail_msg = response.text
        st.error(f"Proses prediksi ditolak (HTTP {response.status_code}): {detail_msg}")
        return

    st.session_state["last_prediction"] = response.json()
    st.session_state["last_image_bytes"] = photo_bytes


def _render_prediction_output(prediction: Dict[str, Any], raw_photo_bytes: bytes) -> None:
    st.success(
        f"Deteksi selesai dalam {prediction['waktu_inferensi_ms']} ms "
        f"({prediction['wilayah_subak']}, {prediction['tanggal_input']}) dan tercatat di MongoDB."
    )

    col_diag, col_conf, col_area, col_algo = st.columns(4)
    col_diag.metric("Hasil Diagnosa", prediction["nama_penyakit"])
    col_conf.metric("Skor Keyakinan", f"{prediction['skor_keyakinan']:.2f}%")
    col_area.metric("Luas Area Terinfeksi", f"{prediction['persentase_bercak']:.2f}%")
    col_algo.metric("Model", prediction["algoritma_model"])

    st.markdown("")

    with st.container(border=True):
        st.markdown(
            '<div class="section-heading">Perbandingan Citra Asli dan Segmentasi Area Terinfeksi (HSV)</div>',
            unsafe_allow_html=True,
        )
        orig_col, overlay_col = st.columns(2, gap="medium")
        with orig_col:
            st.image(
                Image.open(io.BytesIO(raw_photo_bytes)),
                caption=f"Citra Asli ({prediction['resolusi_asli']} px, {prediction['ukuran_kb']} KB)",
                width="stretch",
            )
        with overlay_col:
            overlay_bytes = base64.b64decode(prediction["segmented_image_base64"])
            st.image(
                Image.open(io.BytesIO(overlay_bytes)),
                caption=f"Overlay Area Terinfeksi ({prediction['persentase_bercak']:.2f}% luas daun)",
                width="stretch",
            )

    prob_col, advice_col = st.columns([1, 1.15], gap="large")

    with prob_col:
        with st.container(border=True):
            st.markdown(
                '<div class="section-heading">Probabilitas 5 Kelas Penyakit</div>',
                unsafe_allow_html=True,
            )
            probs_map: Dict[str, float] = prediction.get("probabilitas_kelas", {})
            df_probs = pd.DataFrame(
                {
                    "Kelas Penyakit": list(probs_map.keys()),
                    "Probabilitas (%)": list(probs_map.values()),
                }
            ).sort_values("Probabilitas (%)", ascending=True)

            if not df_probs.empty:
                prob_chart = px.bar(
                    df_probs,
                    x="Probabilitas (%)",
                    y="Kelas Penyakit",
                    orientation="h",
                    text="Probabilitas (%)",
                    color="Kelas Penyakit",
                    color_discrete_map=DISEASE_COLORS,
                    range_x=[0, 116],
                )
                prob_chart.update_traces(
                    texttemplate="%{text:.2f}%", textposition="outside"
                )
                _apply_chart_theme(prob_chart, height=310, show_legend=False)
                prob_chart.update_yaxes(title_text="")
                st.plotly_chart(prob_chart, width="stretch")
            else:
                st.info("Rincian probabilitas kelas belum tersedia.")

    with advice_col:
        with st.container(border=True):
            st.markdown(
                '<div class="section-heading">Saran Penanganan Lapangan</div>',
                unsafe_allow_html=True,
            )
            pred_class = prediction["kelas_prediksi"]
            alert_kind, alert_text = _DISEASE_ALERT_COPY.get(
                pred_class, _DISEASE_ALERT_COPY["Chili___Healthy"]
            )
            getattr(st, alert_kind)(alert_text)

            for step_no, step_text in enumerate(
                prediction.get("rekomendasi_penanganan", []), start=1
            ):
                safe_step = html.escape(str(step_text))
                st.markdown(
                    f'<div class="step-item"><b>{step_no}.</b> {safe_step}</div>',
                    unsafe_allow_html=True,
                )


def render_detection_page() -> None:
    st.markdown(
        """
        <div class="page-header">
            <h1>Deteksi Penyakit Daun Cabai</h1>
            <p>
                Unggah foto daun cabai dari lahan Subak untuk segmentasi area gejala (HSV)
                serta klasifikasi 5 kondisi daun memakai CNN MobileNetV2 atau SVM.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    form_col, preview_col = st.columns([1.05, 1], gap="large")

    with form_col:
        with st.container(border=True):
            st.markdown(
                '<div class="section-heading">Input Pemeriksaan</div>',
                unsafe_allow_html=True,
            )
            leaf_upload = st.file_uploader(
                "Foto Daun Cabai (JPG / PNG, maks. 5 MB)",
                type=["jpg", "jpeg", "png"],
            )
            chosen_model_label = st.selectbox(
                "Algoritma Klasifikasi",
                options=list(MODEL_OPTIONS.keys()),
                index=0,
            )

            subak_col, date_col = st.columns(2)
            with subak_col:
                selected_subak = st.selectbox(
                    "Wilayah Subak / Kelompok Tani",
                    options=WILAYAH_SUBAK_OPTIONS,
                    index=0,
                )
            with date_col:
                selected_date = st.date_input(
                    "Tanggal Pemeriksaan",
                    value=date.today(),
                )

            run_clicked = st.button(
                "Jalankan Deteksi",
                type="primary",
                width="stretch",
                disabled=leaf_upload is None,
            )

    with preview_col:
        with st.container(border=True):
            st.markdown(
                '<div class="section-heading">Pratinjau Citra</div>',
                unsafe_allow_html=True,
            )
            if leaf_upload is not None:
                try:
                    preview_img = Image.open(leaf_upload)
                    st.image(
                        preview_img,
                        caption=f"{leaf_upload.name} ({preview_img.width}x{preview_img.height} px)",
                        width="stretch",
                    )
                except Exception:
                    st.error(
                        "Pratinjau tidak bisa ditampilkan. Pastikan file JPG atau PNG tidak rusak."
                    )
            else:
                st.markdown(
                    """
                    <div class="empty-box">
                        <div style="font-weight:600; color:#1A2E22; margin-bottom:0.25rem;">
                            Belum ada foto yang dipilih
                        </div>
                        <div>
                            Pilih foto daun cabai berformat JPG atau PNG pada formulir di samping kiri.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    if run_clicked and leaf_upload is not None:
        _submit_leaf_prediction(
            leaf_upload, chosen_model_label, selected_subak, selected_date
        )

    if "last_prediction" in st.session_state:
        _render_prediction_output(
            st.session_state["last_prediction"],
            st.session_state["last_image_bytes"],
        )


def _urgency_card_style(urgency_text: str) -> Tuple[str, str]:
    if "TINGGI" in urgency_text:
        return "priority-high", '<span class="tag-err">SIAGA DARURAT</span>'
    if "SEDANG" in urgency_text:
        return "priority-med", '<span class="tag-warn">WASPADA</span>'
    return "priority-low", '<span class="tag-ok">TERKENDALI</span>'


def _render_priority_banner(advisory: Optional[Dict[str, Any]]) -> None:
    if not advisory:
        return

    card_cls, badge_html = _urgency_card_style(advisory.get("tingkat_urgensi", ""))
    safe_region = html.escape(str(advisory.get("wilayah_prioritas", "")))
    safe_message = html.escape(str(advisory.get("pesan_rekomendasi", "")))

    st.markdown(
        f"""
        <div class="priority-card {card_cls}">
            <div class="priority-head">
                <span>Rekomendasi Prioritas Penanganan Wilayah: {safe_region}</span>
                {badge_html}
            </div>
            <p class="priority-body">{safe_message}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_dashboard_charts(stats_payload: Dict[str, Any]) -> None:
    trend_col, donut_col = st.columns([1.45, 1], gap="large")

    with trend_col:
        with st.container(border=True):
            st.markdown(
                '<div class="section-heading">Tren Kasus Penyakit per Bulan</div>',
                unsafe_allow_html=True,
            )
            df_monthly = pd.DataFrame(stats_payload.get("tren_bulanan", []))
            if not df_monthly.empty:
                trend_fig = px.line(
                    df_monthly,
                    x="bulan",
                    y="jumlah_kasus",
                    color="nama_penyakit",
                    markers=True,
                    labels={"bulan": "Bulan", "jumlah_kasus": "Jumlah Kasus"},
                    color_discrete_map=DISEASE_COLORS,
                )
                trend_fig.update_traces(line=dict(width=2.2), marker=dict(size=7))
                trend_fig.update_layout(hovermode="x unified")
                _apply_chart_theme(trend_fig, height=340, show_legend=True)
                st.plotly_chart(trend_fig, width="stretch")
            else:
                st.info("Data tren bulanan belum tersedia.")

    with donut_col:
        with st.container(border=True):
            st.markdown(
                '<div class="section-heading">Proporsi Kondisi Daun Cabai</div>',
                unsafe_allow_html=True,
            )
            df_classes = pd.DataFrame(stats_payload.get("total_per_penyakit", []))
            if not df_classes.empty:
                donut_fig = px.pie(
                    df_classes,
                    names="nama_penyakit",
                    values="jumlah_kasus",
                    hole=0.52,
                    color="nama_penyakit",
                    color_discrete_map=DISEASE_COLORS,
                )
                donut_fig.update_traces(
                    textinfo="percent+value",
                    textposition="inside",
                    marker=dict(line=dict(color="#FFFFFF", width=2)),
                )
                _apply_chart_theme(donut_fig, height=340, show_legend=True)
                st.plotly_chart(donut_fig, width="stretch")
            else:
                st.info("Data proporsi kelas belum tersedia.")

    with st.container(border=True):
        st.markdown(
            '<div class="section-heading">Sebaran Kasus per Wilayah Subak / Sentra Cabai</div>',
            unsafe_allow_html=True,
        )
        df_subak = pd.DataFrame(stats_payload.get("distribusi_per_wilayah", []))
        if not df_subak.empty:
            present_cols = [
                col for col in _REGION_CHART_LABELS if col in df_subak.columns
            ]
            df_subak_long = df_subak.melt(
                id_vars=["wilayah_subak"],
                value_vars=present_cols,
                var_name="Jenis",
                value_name="Jumlah Kasus",
            )
            df_subak_long["Jenis"] = df_subak_long["Jenis"].map(_REGION_CHART_LABELS)

            subak_fig = px.bar(
                df_subak_long,
                x="wilayah_subak",
                y="Jumlah Kasus",
                color="Jenis",
                barmode="group",
                text="Jumlah Kasus",
                labels={"wilayah_subak": "Wilayah Subak"},
                color_discrete_map=DISEASE_COLORS,
            )
            subak_fig.update_traces(textposition="outside")
            _apply_chart_theme(subak_fig, height=360, show_legend=True)
            st.plotly_chart(subak_fig, width="stretch")
        else:
            st.info("Data sebaran wilayah belum tersedia.")


def _render_records_table() -> None:
    with st.container(border=True):
        st.markdown(
            '<div class="section-heading">Riwayat Pemeriksaan MongoDB</div>',
            unsafe_allow_html=True,
        )
        col_region, col_disease, col_limit = st.columns([1.3, 1.3, 0.8])
        with col_region:
            chosen_region = st.selectbox(
                "Filter Wilayah Subak",
                options=["Semua"] + WILAYAH_SUBAK_OPTIONS,
                index=0,
            )
        with col_disease:
            chosen_disease_label = st.selectbox(
                "Filter Diagnosa",
                options=list(DISEASE_FILTER_OPTIONS.keys()),
                index=0,
            )
            chosen_disease_code = DISEASE_FILTER_OPTIONS[chosen_disease_label]
        with col_limit:
            row_limit = st.number_input(
                "Maksimal Baris", min_value=10, max_value=500, value=100, step=10
            )

        query_params: Dict[str, Any] = {"limit": int(row_limit)}
        if chosen_region != "Semua":
            query_params["wilayah"] = chosen_region
        if chosen_disease_code != "Semua":
            query_params["penyakit"] = chosen_disease_code

        try:
            records_resp = requests.get(
                f"{API_BASE_URL}/api/records", params=query_params, timeout=15
            )
            records_resp.raise_for_status()
            rows = records_resp.json().get("data", [])
        except requests.RequestException as exc:
            st.error(f"Gagal memuat data riwayat dari `/api/records`: {exc}")
            return

        if not rows:
            st.info("Tidak ada data pemeriksaan yang cocok dengan filter terpilih.")
            return

        df_raw = pd.DataFrame(rows)
        column_labels = {
            "tanggal_input": "Tanggal",
            "wilayah_subak": "Wilayah Subak",
            "nama_file": "Nama File",
            "algoritma_model": "Model",
            "nama_penyakit": "Diagnosa",
            "skor_keyakinan": "Keyakinan (%)",
            "persentase_bercak": "Luas Gejala (%)",
            "resolusi_asli": "Resolusi",
            "ukuran_kb": "Ukuran (KB)",
        }
        visible_keys = [key for key in column_labels if key in df_raw.columns]
        df_table = df_raw[visible_keys].rename(columns=column_labels)

        st.dataframe(
            df_table,
            width="stretch",
            hide_index=True,
            column_config={
                "Keyakinan (%)": st.column_config.ProgressColumn(
                    "Keyakinan (%)", format="%.1f%%", min_value=0, max_value=100
                ),
                "Luas Gejala (%)": st.column_config.ProgressColumn(
                    "Luas Gejala (%)", format="%.1f%%", min_value=0, max_value=100
                ),
                "Ukuran (KB)": st.column_config.NumberColumn(
                    "Ukuran (KB)", format="%.1f KB"
                ),
            },
        )

        st.download_button(
            label="Unduh Riwayat (CSV)",
            data=df_table.to_csv(index=False).encode("utf-8"),
            file_name="riwayat_deteksi_cabai_bali.csv",
            mime="text/csv",
        )


def render_dashboard_page() -> None:
    title_col, refresh_col = st.columns([5, 1.2], vertical_alignment="bottom")
    with title_col:
        st.markdown(
            """
            <div class="page-header" style="margin-bottom:0.8rem;">
                <h1>Dashboard Pemantauan Agri Chili</h1>
                <p>
                    Ringkasan agregasi pemeriksaan MongoDB pada 5 sentra cabai Bali
                    untuk memantau sebaran penyakit dan prioritas tindakan lapangan.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with refresh_col:
        if st.button("Muat Ulang Data", width="stretch"):
            st.rerun()

    try:
        stats_resp = requests.get(f"{API_BASE_URL}/api/statistics", timeout=15)
        stats_resp.raise_for_status()
        stats_payload = stats_resp.json()
    except requests.RequestException as exc:
        st.error(f"Gagal mengambil statistik dari `/api/statistics`: {exc}")
        return

    kpi_data = stats_payload.get("ringkasan_kpi", {})
    col_total, col_infected, col_conf, col_lesion = st.columns(4)
    col_total.metric("Total Pemeriksaan", f"{kpi_data.get('total_pemeriksaan', 0)} sampel")
    col_infected.metric(
        "Kasus Terinfeksi",
        f"{kpi_data.get('total_terinfeksi', 0)} kasus ({kpi_data.get('persentase_terinfeksi', 0.0):.1f}%)",
    )
    col_conf.metric("Rata-rata Keyakinan", f"{kpi_data.get('rata_rata_keyakinan', 0.0):.2f}%")
    col_lesion.metric("Rata-rata Luas Gejala", f"{kpi_data.get('rata_rata_bercak', 0.0):.2f}%")

    _render_priority_banner(stats_payload.get("rekomendasi_prioritas"))
    _render_dashboard_charts(stats_payload)
    _render_records_table()


active_menu = _render_sidebar()
if active_menu == "Deteksi Penyakit Daun":
    render_detection_page()
else:
    render_dashboard_page()
