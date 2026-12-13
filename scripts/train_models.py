"""
Train GTIS Group 3 ML Models:
1. Fire Source Classifier (RandomForest + HistGradientBoosting Voting Ensemble)
2. Thermal Density Estimator (RandomForestRegressor)
3. Thermal Anomaly Detector (IsolationForest on persistent baseline)

Saves trained artifacts and evaluation metrics to backend/models/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
    VotingClassifier,
)
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.data_pipeline.firms_loader import FEATURE_COLUMNS, build_training_dataset


def main() -> None:
    models_dir = ROOT / "backend" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    print("Generating multi-source thermal benchmark dataset (2,400 events)...")
    df = build_training_dataset(n_samples=2400, seed=42)
    X = df[FEATURE_COLUMNS]
    y_raw = df["label"]

    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    rf = RandomForestClassifier(n_estimators=220, max_depth=14, random_state=42, n_jobs=-1)
    hgb = HistGradientBoostingClassifier(max_iter=180, max_depth=8, learning_rate=0.08, random_state=42)
    ensemble = VotingClassifier(
        estimators=[("rf", rf), ("hgb", hgb)],
        voting="soft",
        weights=[1, 1],
    )

    print("Running 5-fold Stratified Cross-Validation...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(ensemble, X_train, y_train, cv=cv, scoring="f1_macro")

    print("Fitting Fire Source Ensemble Classifier...")
    ensemble.fit(X_train, y_train)
    y_pred = ensemble.predict(X_test)

    acc = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    cm = confusion_matrix(y_test, y_pred).tolist()
    report = classification_report(
        y_test, y_pred, target_names=list(le.classes_), output_dict=True
    )

    # Feature importances from fitted RandomForest component
    fitted_rf = ensemble.named_estimators_["rf"]
    importances = sorted(
        [
            {"feature": col, "importance": round(float(imp), 4)}
            for col, imp in zip(FEATURE_COLUMNS, fitted_rf.feature_importances_)
        ],
        key=lambda x: x["importance"],
        reverse=True,
    )

    print("Training Thermal Density Regressor (MW/km2)...")
    y_dens = df["thermal_density_mw_km2"]
    Xd_train, Xd_test, yd_train, yd_test = train_test_split(
        X, y_dens, test_size=0.20, random_state=42
    )
    dens_reg = RandomForestRegressor(n_estimators=160, max_depth=12, random_state=42, n_jobs=-1)
    dens_reg.fit(Xd_train, yd_train)
    yd_pred = dens_reg.predict(Xd_test)
    dens_r2 = float(r2_score(yd_test, yd_pred))
    dens_mae = float(mean_absolute_error(yd_test, yd_pred))

    print("Training IsolationForest Anomaly Detector on routine thermal baselines...")
    persistent_X = df[df["label"] == "persistent_thermal_source"][FEATURE_COLUMNS]
    anom_det = IsolationForest(n_estimators=150, contamination=0.05, random_state=42)
    anom_det.fit(persistent_X)

    # Save artifacts
    joblib.dump(ensemble, models_dir / "fire_classifier.joblib")
    joblib.dump(dens_reg, models_dir / "density_regressor.joblib")
    joblib.dump(anom_det, models_dir / "anomaly_detector.joblib")
    joblib.dump(le, models_dir / "label_encoder.joblib")

    metrics = {
        "dataset_size": len(df),
        "feature_count": len(FEATURE_COLUMNS),
        "classes": list(le.classes_),
        "classifier": {
            "model_type": "VotingEnsemble(RandomForest + HistGradientBoosting)",
            "test_accuracy": round(acc, 4),
            "test_macro_f1": round(macro_f1, 4),
            "cv_macro_f1_mean": round(float(np.mean(cv_scores)), 4),
            "cv_macro_f1_std": round(float(np.std(cv_scores)), 4),
            "confusion_matrix": cm,
            "per_class_report": {
                k: {
                    "precision": round(float(v["precision"]), 4),
                    "recall": round(float(v["recall"]), 4),
                    "f1": round(float(v["f1-score"]), 4),
                }
                for k, v in report.items()
                if k in le.classes_
            },
        },
        "density_regressor": {
            "model_type": "RandomForestRegressor",
            "r2_score": round(dens_r2, 4),
            "mae_mw_km2": round(dens_mae, 2),
        },
        "anomaly_detector": {
            "model_type": "IsolationForest",
            "baseline_samples": len(persistent_X),
        },
        "top_features": importances[:12],
    }

    (models_dir / "model_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(f"Done! Accuracy={acc:.4f}, Macro-F1={macro_f1:.4f}, Density-R2={dens_r2:.4f}")
    print(f"Saved artifacts to {models_dir}")


if __name__ == "__main__":
    main()
