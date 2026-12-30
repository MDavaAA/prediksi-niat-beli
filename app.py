# Aplikasi Streamlit: memprediksi apakah pengunjung toko online akan belanja
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Niat Beli", page_icon="🛒")


@st.cache_resource  # model cukup dimuat sekali
def load_bundle():
    return joblib.load(Path(__file__).parent / "model_terbaik.joblib")


b = load_bundle()
st.title("Prediksi niat beli pengunjung toko online")
st.write(f"Model: **{b['name']}** (F1 data uji: {b['metrics']['f1']:.2f})")

label = {
    "Administrative": "Jumlah halaman akun dibuka",
    "Administrative_Duration": "Lama di halaman akun (detik)",
    "Informational": "Jumlah halaman informasi dibuka",
    "Informational_Duration": "Lama di halaman informasi (detik)",
    "ProductRelated": "Jumlah halaman produk dibuka",
    "ProductRelated_Duration": "Lama di halaman produk (detik)",
    "BounceRates": "Bounce rate (0 sampai 0,2)",
    "ExitRates": "Exit rate (0 sampai 0,2)",
    "PageValues": "Nilai halaman (PageValues)",
    "SpecialDay": "Kedekatan dengan hari spesial (0 sampai 1)",
    "Month": "Bulan",
    "OperatingSystems": "Kode sistem operasi",
    "Browser": "Kode browser",
    "Region": "Kode wilayah",
    "TrafficType": "Kode sumber kunjungan",
    "VisitorType": "Jenis pengunjung",
    "Weekend": "Akhir pekan",
}

data = {}
with st.form("input"):
    col1, col2 = st.columns(2)
    with col1:
        for k in b["num_cols"]:
            data[k] = st.number_input(label.get(k, k), min_value=0.0,
                                      value=float(b["defaults"][k]), format="%.3f")
    with col2:
        for k in b["cat_cols"]:
            data[k] = st.selectbox(label.get(k, k), b["options"][k])
    kirim = st.form_submit_button("Prediksi")

if kirim:
    X = pd.DataFrame([data])[b["num_cols"] + b["cat_cols"]]
    hasil = b["model"].predict(X)[0]
    skor = b["model"].predict_proba(X)[0, 1]
    if hasil == 1:
        st.success("Pengunjung diperkirakan akan belanja.")
    else:
        st.warning("Pengunjung diperkirakan tidak belanja.")
    st.metric("Skor model untuk kelas beli", f"{skor:.1%}")
