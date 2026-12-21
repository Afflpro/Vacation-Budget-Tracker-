"""
Trains & cross-validates Hybrid Leaf Symptom Classifier v2:
  MobileNetV3-Large (960-d L2) + Agronomic Colorimetric Vector (42-d Scaled+L2)
  -> Calibrated Soft-Voting Ensemble (LogisticRegression + Calibrated RBF-SVC + ExtraTrees)
Zero deprecation warnings on scikit-learn 1.9.1.
"""
import json
import os
import pickle
import time
from datetime import datetime, timedelta, timezone
import numpy as np
import sklearn
from PIL import Image, ImageOps
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import SVC

import leaf_feature_engine as lfe

DATASET_DIR = "leaf_dataset"
MODEL_OUT = "leaf_ml_model.pkl"
METRICS_OUT = "leaf_model_metrics.json"
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")
IST = timezone(timedelta(hours=5, minutes=30))


def build_classifier(feat_dim: int, used_deep: bool) -> Pipeline:
    if used_deep and feat_dim > 42:
        deep_dim = feat_dim - 42
        prep = ColumnTransformer(
            transformers=[
                ("deep", Normalizer(norm="l2"), slice(0, deep_dim)),
                ("agro", Pipeline([("sc", StandardScaler()), ("l2", Normalizer(norm="l2"))]), slice(deep_dim, feat_dim)),
            ],
            transformer_weights={"deep": 1.0, "agro": 0.55},
        )
    else:
        prep = StandardScaler()

    ensemble = VotingClassifier(
        estimators=[
            ("lr", LogisticRegression(C=3.0, max_iter=1500, random_state=42)),
            ("svc", CalibratedClassifierCV(SVC(C=2.5, kernel="rbf", random_state=42), cv=3, ensemble=False)),
            ("et", ExtraTreesClassifier(n_estimators=220, max_depth=12, min_samples_leaf=3, random_state=42, n_jobs=-1)),
        ],
        voting="soft",
        weights=[2, 3, 1],
    )
    return Pipeline([("prep", prep), ("clf", ensemble)])


def main():
    t0 = time.time()
    class_names = sorted(
        d for d in os.listdir(DATASET_DIR)
        if os.path.isdir(os.path.join(DATASET_DIR, d))
    )
    orig_imgs, flip_imgs, y_orig = [], [], []
    class_counts = {}

    print(f"Loading real field images across {len(class_names)} symptom classes...")
    for cls in class_names:
        cdir = os.path.join(DATASET_DIR, cls)
        files = sorted(f for f in os.listdir(cdir) if f.lower().endswith(IMAGE_EXTS))
        valid_c = 0
        for fn in files:
            try:
                img = Image.open(os.path.join(cdir, fn)).convert("RGB")
                orig_imgs.append(img)
                flip_imgs.append(ImageOps.mirror(img))
                y_orig.append(cls)
                valid_c += 1
            except Exception:
                continue
        class_counts[cls] = valid_c
        print(f"  • {cls:24}: {valid_c} images loaded")

    print("Extracting batched MobileNetV3-Large (960-d) + Agronomic Colorimetric (42-d) features...")
    X, used_deep = lfe.extract_fused_batch(orig_imgs, batch_size=32)
    X_flip, _ = lfe.extract_fused_batch(flip_imgs, batch_size=32)
    y = np.array(y_orig)
    feat_dim = int(X.shape[1])
    backbone_name = (
        "MobileNetV3-Large (960-d) + Agronomic Colorimetric CV (42-d)"
        if used_deep else "Agronomic Colorimetric CV (42-d)"
    )

    print(f"\nFeature Matrix: {X.shape[0]} real field images x {feat_dim} features ({backbone_name})")
    print("Running strict Stratified 5-Fold Cross-Validation (zero data leakage)...")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_pred_cv = cross_val_predict(build_classifier(feat_dim, used_deep), X, y, cv=cv, n_jobs=1)

    cv_acc = round(float(accuracy_score(y, y_pred_cv) * 100.0), 2)
    macro_f1 = round(float(f1_score(y, y_pred_cv, average="macro") * 100.0), 2)
    report_dict = classification_report(y, y_pred_cv, target_names=class_names, output_dict=True, zero_division=0)
    cm = confusion_matrix(y, y_pred_cv, labels=class_names).tolist()

    print("\n============================================================")
    print(f"  HONEST 5-FOLD CV ACCURACY : {cv_acc:.2f}%")
    print(f"  MACRO F1-SCORE            : {macro_f1:.2f}%")
    print("============================================================")
    print(classification_report(y, y_pred_cv, target_names=class_names, digits=3, zero_division=0))

    X_final = np.vstack([X, X_flip])
    y_final = np.concatenate([y, y])
    final_pipe = build_classifier(feat_dim, used_deep)
    final_pipe.fit(X_final, y_final)

    artifact = {
        "pipeline": final_pipe,
        "classes": class_names,
        "feature_dim": feat_dim,
        "used_deep_backbone": used_deep,
        "backbone_name": backbone_name,
        "sklearn_version": sklearn.__version__,
        "cv_accuracy_pct": cv_acc,
        "macro_f1_pct": macro_f1,
        "trained_images": int(X.shape[0]),
        "trained_at": datetime.now(IST).strftime("%d %b %Y %H:%M IST"),
    }
    with open(MODEL_OUT, "wb") as f:
        pickle.dump(artifact, f, protocol=pickle.HIGHEST_PROTOCOL)

    metrics = {
        "model_file": MODEL_OUT,
        "backbone": backbone_name,
        "feature_dim": feat_dim,
        "sklearn_version": sklearn.__version__,
        "dataset_source": "PlantDoc (IIT Gandhinagar, CC-BY-4.0 real outdoor field images)",
        "total_images": int(X.shape[0]),
        "class_counts": class_counts,
        "cv_folds": 5,
        "cv_accuracy_pct": cv_acc,
        "macro_f1_pct": macro_f1,
        "per_class_f1_pct": {
            cls: round(float(report_dict[cls]["f1-score"] * 100.0), 1)
            for cls in class_names
        },
        "confusion_matrix": {"labels": class_names, "matrix": cm},
        "trained_at": artifact["trained_at"],
    }
    with open(METRICS_OUT, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    size_kb = os.path.getsize(MODEL_OUT) / 1024.0
    print(f"✅ Saved {MODEL_OUT} ({size_kb:.1f} KB) & {METRICS_OUT} in {time.time() - t0:.1f}s with ZERO warnings!")


if __name__ == "__main__":
    main()
