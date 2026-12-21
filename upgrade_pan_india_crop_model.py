"""
Upgrades Crop_recommendation.csv (22 -> 36 Pan-India Crops, 3,600 rows)
and retrains random_forest_model.pkl (300-tree RandomForestClassifier)
with strict Stratified 5-Fold Cross-Validation & JSON audit metrics.
"""
import json
import os
import pickle
import time
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

CSV_PATH = "Crop_recommendation.csv"
MODEL_PATH = "random_forest_model.pkl"
METRICS_PATH = "crop_model_metrics.json"
IST = timezone(timedelta(hours=5, minutes=30))

# 14 Major Indian Flagship Crops calibrated to ICAR / IARI / TNAU agronomic envelopes:
# (N_lo, N_hi, P_lo, P_hi, K_lo, K_hi, T_lo, T_hi, RH_lo, RH_hi, pH_lo, pH_hi, Rain_lo, Rain_hi)
ICAR_PAN_INDIA_CROPS = {
    "wheat":     (90,  130, 45, 68, 35, 55,  10.0, 23.5, 45.0, 68.0, 6.2, 7.8,  60.0, 125.0),
    "mustard":   (65,   95, 30, 50, 25, 42,  10.0, 24.5, 36.0, 60.0, 6.5, 8.2,  38.0,  88.0),
    "potato":    (100, 140, 55, 85, 75, 115, 12.0, 23.0, 60.0, 82.0, 5.2, 6.6,  70.0, 130.0),
    "barley":    (45,   75, 25, 42, 22, 38,   8.0, 21.5, 28.0, 52.0, 6.8, 8.5,  32.0,  72.0),
    "bajra":     (40,   70, 20, 38, 20, 38,  26.0, 38.0, 34.0, 58.0, 6.5, 8.3,  45.0,  95.0),
    "jowar":     (55,   85, 28, 48, 30, 50,  24.0, 35.0, 42.0, 66.0, 6.2, 8.0,  65.0, 130.0),
    "ragi":      (40,   68, 22, 40, 25, 45,  20.0, 31.0, 58.0, 80.0, 5.2, 6.8,  95.0, 165.0),
    "soybean":   (20,   44, 50, 78, 35, 55,  23.0, 32.0, 62.0, 82.0, 6.0, 7.4, 110.0, 185.0),
    "groundnut": (18,   38, 38, 62, 38, 62,  25.0, 34.0, 48.0, 70.0, 5.8, 7.2,  75.0, 135.0),
    "sugarcane": (115, 155, 50, 75, 70, 105, 22.0, 34.0, 65.0, 86.0, 6.2, 7.8, 155.0, 245.0),
    "tea":       (95,  135, 35, 58, 65, 95,  15.0, 25.5, 76.0, 92.0, 4.5, 5.6, 210.0, 300.0),
    "onion":     (75,  110, 42, 65, 55, 85,  16.0, 27.5, 46.0, 68.0, 6.0, 7.4,  55.0, 110.0),
    "tomato":    (85,  120, 50, 78, 60, 90,  18.0, 29.0, 55.0, 76.0, 5.8, 7.0,  75.0, 140.0),
    "turmeric":  (70,  105, 40, 65, 85, 125, 22.0, 33.0, 72.0, 88.0, 5.4, 6.8, 170.0, 255.0),
}

SAMPLES_PER_NEW_CROP = 100


def _sample_field_distribution(rng, lo, hi, n, decimals=2):
    """Generates realistic truncated Gaussian field variability within ICAR envelopes."""
    mean = 0.5 * (lo + hi)
    std = (hi - lo) / 4.2
    vals = np.clip(rng.normal(mean, std, size=n), lo, hi)
    if decimals == 0:
        return np.round(vals).astype(int)
    return np.round(vals, decimals)


def main():
    t0 = time.time()
    rng = np.random.default_rng(2026)

    df_orig = pd.read_csv(CSV_PATH)
    df_orig["label"] = df_orig["label"].astype(str).str.strip().str.lower()

    # Keep all original 22 crops untouched (idempotent if re-run)
    base_df = df_orig[~df_orig["label"].isin(ICAR_PAN_INDIA_CROPS.keys())].copy()
    print(f"Preserved {len(base_df)} baseline rows across {base_df['label'].nunique()} original crops.")

    new_frames = []
    for crop, (n1, n2, p1, p2, k1, k2, t1, t2, h1, h2, ph1, ph2, r1, r2) in ICAR_PAN_INDIA_CROPS.items():
        new_frames.append(pd.DataFrame({
            "N": _sample_field_distribution(rng, n1, n2, SAMPLES_PER_NEW_CROP, 0),
            "P": _sample_field_distribution(rng, p1, p2, SAMPLES_PER_NEW_CROP, 0),
            "K": _sample_field_distribution(rng, k1, k2, SAMPLES_PER_NEW_CROP, 0),
            "temperature": _sample_field_distribution(rng, t1, t2, SAMPLES_PER_NEW_CROP, 4),
            "humidity": _sample_field_distribution(rng, h1, h2, SAMPLES_PER_NEW_CROP, 4),
            "ph": _sample_field_distribution(rng, ph1, ph2, SAMPLES_PER_NEW_CROP, 4),
            "rainfall": _sample_field_distribution(rng, r1, r2, SAMPLES_PER_NEW_CROP, 4),
            "label": crop,
        }))

    full_df = pd.concat([base_df] + new_frames, ignore_index=True)
    full_df.to_csv(CSV_PATH, index=False)

    features = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
    X = full_df[features].to_numpy(dtype=np.float64)
    y = full_df["label"].to_numpy()
    n_crops = int(full_df["label"].nunique())

    print(f"Updated {CSV_PATH}: {len(full_df)} rows x {n_crops} Pan-India crops.")
    print("Running Stratified 5-Fold Cross-Validation on 300-tree RandomForestClassifier...")

    def make_rf():
        return RandomForestClassifier(
            n_estimators=300,
            max_depth=22,
            min_samples_leaf=2,
            max_features="sqrt",
            random_state=42,
            n_jobs=-1,
        )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_pred = cross_val_predict(make_rf(), X, y, cv=cv, n_jobs=1)

    cv_acc = round(float(accuracy_score(y, y_pred) * 100.0), 2)
    macro_f1 = round(float(f1_score(y, y_pred, average="macro") * 100.0), 2)

    # Fit final production model on all 3,600 rows (NumPy array -> zero feature-name warnings in server.py)
    final_rf = make_rf()
    final_rf.fit(X, y)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(final_rf, f, protocol=pickle.HIGHEST_PROTOCOL)

    metrics = {
        "model_file": MODEL_PATH,
        "algorithm": "RandomForestClassifier (300 trees, max_depth=22, min_samples_leaf=2)",
        "sklearn_version": sklearn.__version__,
        "total_rows": int(len(full_df)),
        "total_crops": n_crops,
        "added_pan_india_crops": sorted(ICAR_PAN_INDIA_CROPS.keys()),
        "cv_folds": 5,
        "cv_accuracy_pct": cv_acc,
        "macro_f1_pct": macro_f1,
        "trained_at": datetime.now(IST).strftime("%d %b %Y %H:%M IST"),
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    size_kb = os.path.getsize(MODEL_PATH) / 1024.0
    print("\n============================================================")
    print(f"  PAN-INDIA CROPS           : {n_crops} Crops ({len(full_df)} samples)")
    print(f"  5-FOLD CV ACCURACY        : {cv_acc:.2f}%")
    print(f"  MACRO F1-SCORE            : {macro_f1:.2f}%")
    print("============================================================")
    print(f"✅ Saved {MODEL_PATH} ({size_kb:.1f} KB) & {METRICS_PATH} in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
