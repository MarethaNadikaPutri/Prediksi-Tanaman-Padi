
"""Modul inti: pemuatan data, pipeline model, dan evaluasi."""

import json
import os

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

# Lokasi direktori
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Lokasi dataset
DATA_FILE = os.environ.get(
    "PADI_DATA",
    os.path.join(
        BASE_DIR,
        "indonesia_ketahanan_pangan_padi_enriched.csv"
    )
)

# Lokasi penyimpanan model dan parameter
MODEL_DIR = os.path.join(BASE_DIR, "model")
PARAM_FILE = os.path.join(BASE_DIR, "parameter_terbaik.txt")

RANDOM_STATE = 42

TARGET = "unhusked_rice_yield_ton_ha"

NUM_COLS = [
    "seasonal_rainfall_mm",
    "cultivated_area_hectares",
    "pest_infestation_severity_pct",
    "fertilizer_subsidy_quota_kg",
    "bulan_panen"
]

CAT_COLS = [
    "farming_ecosystem_type",
    "rice_variety_planted",
    "farm_mechanization_level",
    "province"
]

FEATURES = NUM_COLS + CAT_COLS

LABEL = {
    "seasonal_rainfall_mm": "Curah hujan musiman (mm)",
    "cultivated_area_hectares": "Luas panen (ha)",
    "pest_infestation_severity_pct": "Serangan hama (%)",
    "fertilizer_subsidy_quota_kg": "Kuota pupuk subsidi (kg)",
    "bulan_panen": "Bulan panen",
    "farming_ecosystem_type": "Ekosistem sawah",
    "rice_variety_planted": "Varietas padi",
    "farm_mechanization_level": "Tingkat mekanisasi",
    "province": "Provinsi",
}

# Hiperparameter bawaan (dipakai jika parameter_terbaik.txt tidak memuat model tsb.)
DEFAULT_PARAMS = {
    "Random Forest": {"n_estimators": 200, "max_depth": 10, "min_samples_split": 10,
                      "min_samples_leaf": 4, "max_features": 0.5},
    "XGBoost": {"n_estimators": 400, "learning_rate": 0.05, "max_depth": 5,
                "subsample": 0.8, "colsample_bytree": 0.8},
}
MODEL_NAMES = ["Random Forest"] + (["XGBoost"] if HAS_XGB else [])


def model_path(name):
    return os.path.join(MODEL_DIR, "model_" + name.lower().replace(" ", "_") + ".joblib")



def load_data(path=DATA_FILE):
    # Periksa apakah file dataset tersedia
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {path}. "
            "Pastikan file CSV sudah diunggah ke repository "
            "dan nama filenya sesuai."
        )

    # Membaca dataset
    df = pd.read_csv(path)

    # Mengolah tanggal panen
    df["harvest_date"] = pd.to_datetime(df["harvest_date"])

    # Membuat kolom bulan panen
    df["bulan_panen"] = df["harvest_date"].dt.month

    # Menghapus data kosong pada fitur dan target
    return df.dropna(
        subset=FEATURES + [TARGET]
    ).reset_index(drop=True)


def load_params(name):
    params = dict(DEFAULT_PARAMS[name])
    if os.path.exists(PARAM_FILE):
        with open(PARAM_FILE) as f:
            saved = json.load(f).get(name)
        if saved:
            params.update(saved)
    return params


def build_pipeline(name, params=None):
    params = params or load_params(name)
    prep = ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
    ])
    if name == "XGBoost":
        if not HAS_XGB:
            raise ImportError("xgboost belum terpasang: pip install xgboost")
        model = XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1, tree_method="hist", **params)
    else:
        model = RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1, **params)
    return Pipeline([("prep", prep), ("model", model)])


def split_data(df):
    """Pembagian 80/20 yang sama persis dengan prediksi_padi.py (random_state=42)."""
    X, y = df[FEATURES], df[TARGET]
    return train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)


def metrics(y_true, y_pred):
    return {"R2": float(r2_score(y_true, y_pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "MAE": float(mean_absolute_error(y_true, y_pred)),
            "MAPE (%)": float(mean_absolute_percentage_error(y_true, y_pred) * 100)}
