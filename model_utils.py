# ==========================
# model_utils.py
# Model Persistence Helpers
# ==========================

import joblib
import os

MODEL_DIR = "saved_models"

os.makedirs(MODEL_DIR, exist_ok=True)

def save_model(model, name):
    path = os.path.join(MODEL_DIR, f"{name}.joblib")
    joblib.dump(model, path)
    print(f"✅ Model saved: {path}")

def load_model(name):
    path = os.path.join(MODEL_DIR, f"{name}.joblib")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found: {path}")
    return joblib.load(path)
