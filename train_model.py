"""Melatih model Random Forest (dan XGBoost jika terpasang) lalu menyimpannya ke folder model/.

Jalankan:  python train_model.py
Hiperparameter dibaca dari parameter_terbaik.txt (hasil tuning prediksi_padi.py).
"""
import os

import joblib

import padi_core as core

os.makedirs(core.MODEL_DIR, exist_ok=True)
df = core.load_data()
X_train, X_test, y_train, y_test = core.split_data(df)
print(f"Data: {len(df)} baris | latih {len(X_train)} | uji {len(X_test)}")

if not core.HAS_XGB:
    print("[PERINGATAN] xgboost belum terpasang -> hanya Random Forest yang disimpan. "
          "Jalankan 'pip install xgboost' lalu ulangi.")

for name in core.MODEL_NAMES:
    pipe = core.build_pipeline(name)
    pipe.fit(X_train, y_train)
    m = core.metrics(y_test, pipe.predict(X_test))
    joblib.dump(pipe, core.model_path(name), compress=3)
    print(f"{name}: " + " | ".join(f"{k}={v:.4f}" for k, v in m.items())
          + f"  -> {os.path.basename(core.model_path(name))}")
