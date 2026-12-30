"""Dashboard Streamlit: Prediksi Produktivitas Padi di Indonesia (Random Forest dan XGBoost)."""
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.inspection import permutation_importance

import padi_core as core

st.set_page_config(page_title="Prediksi Produktivitas Padi", page_icon="🌾", layout="wide")
sns.set_theme(style="whitegrid")

MONTHS = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli",
          "Agustus", "September", "Oktober", "November", "Desember"]


# ------------------------------------------------------------------ data & model
@st.cache_data
def get_data():
    return core.load_data()


@st.cache_resource
def get_models():
    """Muat model dari folder model/; jika tidak ada atau tidak kompatibel, latih ulang."""
    df = get_data()
    X_train, _, y_train, _ = core.split_data(df)
    models = {}
    for name in core.MODEL_NAMES:
        pipe = None
        path = core.model_path(name)
        if os.path.exists(path):
            try:
                pipe = joblib.load(path)
            except Exception:
                pipe = None
        if pipe is None:
            pipe = core.build_pipeline(name)
            pipe.fit(X_train, y_train)
        models[name] = pipe
    return models


@st.cache_data
def get_evaluation(_models):
    df = get_data()
    _, X_test, y_train, y_test = core.split_data(df)
    rows, preds, imps = [], {}, {}
    base = np.full(len(y_test), y_train.mean())
    rows.append({"Model": "Baseline (rata-rata)", **core.metrics(y_test, base)})
    for name, pipe in _models.items():
        preds[name] = pipe.predict(X_test)
        rows.append({"Model": name, **core.metrics(y_test, preds[name])})
        pi = permutation_importance(pipe, X_test, y_test, n_repeats=3,
                                    random_state=core.RANDOM_STATE, scoring="r2", n_jobs=1)
        imps[name] = pd.Series(pi.importances_mean, index=core.FEATURES).sort_values()
    return pd.DataFrame(rows), y_test.values, preds, imps


df = get_data()
models = get_models()
if not core.HAS_XGB:
    st.warning("XGBoost belum terpasang di lingkungan ini, sehingga hanya Random Forest yang aktif. "
               "Tambahkan `xgboost` ke requirements.txt.")

# ------------------------------------------------------------------ header
st.title("🌾 Prediksi Produktivitas Padi di Indonesia")
st.caption("Berdasarkan faktor iklim dan pertanian · Algoritma Random Forest dan XGBoost · "
           f"{len(df):,} catatan panen, {df['province'].nunique()} provinsi".replace(",", "."))

tab_pred, tab_eda, tab_eval, tab_about = st.tabs(
    ["Prediksi", "Eksplorasi Data", "Evaluasi Model", "Tentang"])

# ------------------------------------------------------------------ tab 1: prediksi
with tab_pred:
    st.subheader("Masukkan kondisi lahan")
    c1, c2, c3 = st.columns(3)
    with c1:
        eco = st.selectbox(core.LABEL["farming_ecosystem_type"],
                           sorted(df["farming_ecosystem_type"].unique()))
        var = st.selectbox(core.LABEL["rice_variety_planted"],
                           sorted(df["rice_variety_planted"].unique()))
        mech = st.selectbox(core.LABEL["farm_mechanization_level"],
                            sorted(df["farm_mechanization_level"].unique()))
    with c2:
        prov = st.selectbox(core.LABEL["province"], sorted(df["province"].unique()))
        month = st.selectbox(core.LABEL["bulan_panen"], range(1, 13),
                             format_func=lambda m: MONTHS[m - 1], index=5)
        rain = st.slider(core.LABEL["seasonal_rainfall_mm"], 450, 3200, 1300, step=10)
    with c3:
        area = st.number_input(core.LABEL["cultivated_area_hectares"], 0.3, 50.0, 1.2, step=0.1)
        pest = st.slider(core.LABEL["pest_infestation_severity_pct"], 0.0, 45.0, 5.0, step=0.5)
        fert = st.slider(core.LABEL["fertilizer_subsidy_quota_kg"], 100, 450, 290, step=5)

    row = pd.DataFrame([{
        "seasonal_rainfall_mm": rain, "cultivated_area_hectares": area,
        "pest_infestation_severity_pct": pest, "fertilizer_subsidy_quota_kg": fert,
        "bulan_panen": month, "farming_ecosystem_type": eco, "rice_variety_planted": var,
        "farm_mechanization_level": mech, "province": prov}])[core.FEATURES]

    st.divider()
    st.subheader("Hasil prediksi produktivitas")
    cols = st.columns(len(models) + 1)
    preds_now = {}
    for col, (name, pipe) in zip(cols, models.items()):
        preds_now[name] = float(pipe.predict(row)[0])
        col.metric(name, f"{preds_now[name]:.2f} ton/ha")
    eco_mean = df.loc[df["farming_ecosystem_type"] == eco, core.TARGET].mean()
    nat_mean = df[core.TARGET].mean()
    avg_pred = float(np.mean(list(preds_now.values())))
    cols[-1].metric("Rata-rata ekosistem terpilih", f"{eco_mean:.2f} ton/ha",
                    delta=f"{avg_pred - eco_mean:+.2f} vs prediksi", delta_color="off")
    est_total = avg_pred * area
    st.info(f"Perkiraan hasil panen untuk lahan {area:.1f} ha: sekitar **{est_total:.1f} ton GKP** "
            f"(rata-rata data seluruh Indonesia: {nat_mean:.2f} ton/ha). "
            "Rata-rata galat model pada data uji sekitar ±0,53 ton/ha.")

# ------------------------------------------------------------------ tab 2: eksplorasi
with tab_eda:
    st.subheader("Ringkasan data")
    a, b, c, d = st.columns(4)
    a.metric("Jumlah catatan", f"{len(df):,}".replace(",", "."))
    b.metric("Provinsi", df["province"].nunique())
    c.metric("Rata-rata produktivitas", f"{df[core.TARGET].mean():.2f} ton/ha")
    d.metric("Rentang", f"{df[core.TARGET].min():.1f} – {df[core.TARGET].max():.1f}")
    st.dataframe(df.drop(columns=["bulan_panen"]).head(50), use_container_width=True)

    g1, g2 = st.columns(2)
    with g1:
        fig, ax = plt.subplots(figsize=(6, 3.6))
        sns.histplot(df[core.TARGET], bins=40, kde=True, color="#2e7d32", ax=ax)
        ax.set_xlabel("Produktivitas (ton/ha)"); ax.set_title("Distribusi Produktivitas")
        st.pyplot(fig)
    with g2:
        fig, ax = plt.subplots(figsize=(6, 3.6))
        order = df.groupby("farming_ecosystem_type")[core.TARGET].mean().sort_values().index
        sns.boxplot(data=df, y="farming_ecosystem_type", x=core.TARGET, order=order,
                    color="#a5d6a7", ax=ax)
        ax.set_ylabel(""); ax.set_xlabel("Produktivitas (ton/ha)")
        ax.set_title("Produktivitas per Ekosistem Sawah")
        st.pyplot(fig)

    g3, g4 = st.columns(2)
    with g3:
        fig, ax = plt.subplots(figsize=(6, 3.6))
        v = df.groupby("rice_variety_planted")[core.TARGET].mean().sort_values()
        ax.barh(v.index, v.values, color="#388e3c")
        ax.set_xlabel("Rata-rata produktivitas (ton/ha)"); ax.set_title("Produktivitas per Varietas")
        st.pyplot(fig)
    with g4:
        fig, ax = plt.subplots(figsize=(6, 3.6))
        tmp = df.assign(kelas_hujan=pd.cut(df["seasonal_rainfall_mm"],
                                           [0, 800, 1200, 1600, 2000, 2500, 3300]))
        piv = tmp.pivot_table(index="kelas_hujan", columns="farming_ecosystem_type",
                              values=core.TARGET, aggfunc="mean", observed=True)
        piv.index = [f"{int(i.left)}–{int(i.right)}" for i in piv.index]
        piv.plot(marker="o", ax=ax)
        ax.set_xlabel("Curah hujan (mm)"); ax.set_ylabel("Produktivitas (ton/ha)")
        ax.set_title("Curah Hujan vs Produktivitas per Ekosistem"); ax.legend(fontsize=7)
        st.pyplot(fig)
    st.caption("Pengaruh curah hujan terlihat terutama pada sawah tadah hujan; "
               "pada sawah beririgasi hampir datar.")

# ------------------------------------------------------------------ tab 3: evaluasi
with tab_eval:
    st.subheader("Kinerja model pada data uji (20%)")
    with st.spinner("Menghitung evaluasi..."):
        eval_df, y_test, preds, imps = get_evaluation(models)
    st.dataframe(eval_df.style.format({"R2": "{:.4f}", "RMSE": "{:.4f}",
                                       "MAE": "{:.4f}", "MAPE (%)": "{:.2f}"}),
                 use_container_width=True, hide_index=True)
    st.caption("R² makin tinggi makin baik; RMSE, MAE (ton/ha) dan MAPE (%) makin rendah makin baik.")

    cols = st.columns(len(preds))
    for col, (name, p) in zip(cols, preds.items()):
        with col:
            fig, ax = plt.subplots(figsize=(5, 4.2))
            ax.scatter(y_test, p, s=6, alpha=0.35, color="#1b5e20")
            lim = [y_test.min(), y_test.max()]
            ax.plot(lim, lim, "r--", lw=1)
            ax.set_xlabel("Aktual (ton/ha)"); ax.set_ylabel("Prediksi (ton/ha)")
            ax.set_title(f"{name}: Aktual vs Prediksi")
            st.pyplot(fig)

    st.subheader("Faktor yang paling berpengaruh (permutation importance)")
    cols = st.columns(len(imps))
    for col, (name, s) in zip(cols, imps.items()):
        with col:
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.barh([core.LABEL[i] for i in s.index], s.values, color="#388e3c")
            ax.set_xlabel("Penurunan R² saat variabel diacak"); ax.set_title(name)
            st.pyplot(fig)

# ------------------------------------------------------------------ tab 4: tentang
with tab_about:
    st.subheader("Tentang aplikasi")
    st.markdown("""
Aplikasi ini memprediksi **produktivitas padi (ton/ha gabah kering panen)** dari kondisi iklim dan
karakteristik pertanian menggunakan **Random Forest** dan **XGBoost**.

**Variabel masukan:** curah hujan musiman, luas panen, serangan hama, kuota pupuk subsidi, bulan panen,
ekosistem sawah, varietas padi, tingkat mekanisasi, dan provinsi.

**Keterbatasan:**
- Data hanya mencakup tahun 2026 sehingga model belum menguji tren antartahun.
- Faktor iklim hanya curah hujan (tanpa suhu, kelembapan, penyinaran).
- Data kemungkinan merupakan data simulasi; hasil prediksi bersifat indikatif, bukan pengganti data lapangan.
""")
