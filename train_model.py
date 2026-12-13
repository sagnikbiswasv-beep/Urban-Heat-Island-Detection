"""Train the Urban Heat AI model on the included synthetic dataset.

The dataset is synthetic and generated with a predefined temperature formula.
This script intentionally excludes Temperature and Health Impact from inputs,
so the model predicts UHI from the environmental variables used by the generator.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "uhi_dataset.csv"
ARTIFACTS_DIR = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "uhi_model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "model_metrics.json"

FEATURES = [
    "Elevation (m)",
    "Land Cover",
    "Energy Consumption (kWh)",
    "Urban Greenness Ratio (%)",
    "Wind Speed (km/h)",
    "Albedo",
]
TARGET = "UHI Intensity (°C)"
CATEGORICAL_FEATURES = ["Land Cover"]
NUMERIC_FEATURES = [c for c in FEATURES if c not in CATEGORICAL_FEATURES]


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Place uhi_dataset.csv inside the project's data/ folder."
        )

    df = pd.read_csv(DATA_PATH)
    required = FEATURES + [TARGET]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if df[required].isnull().any().any():
        raise ValueError("Required features/target contain missing values. Clean the dataset first.")

    X = df[FEATURES].copy()
    y = df[TARGET].astype(float)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    preprocess = ColumnTransformer(
        transformers=[
            ("land_cover", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("numeric", "passthrough", NUMERIC_FEATURES),
        ],
        remainder="drop",
    )
    model = RandomForestRegressor(
        n_estimators=350,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    pipeline = Pipeline([
        ("preprocessor", preprocess),
        ("model", model),
    ])
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    mae = float(mean_absolute_error(y_test, preds))
    rmse = float(mean_squared_error(y_test, preds) ** 0.5)
    r2 = float(r2_score(y_test, preds))

    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out().tolist()
    importances = pipeline.named_steps["model"].feature_importances_.tolist()
    importance = sorted(
        [{"feature": str(f), "importance": float(v)} for f, v in zip(feature_names, importances)],
        key=lambda item: item["importance"],
        reverse=True,
    )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    metrics = {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "dataset_rows": int(len(df)),
        "features": FEATURES,
        "target": TARGET,
        "feature_importance": importance,
        "data_note": "Synthetic data generated from predefined environmental relationships; not observed satellite or field measurements.",
        "split_note": "Random 80/20 split of independently generated synthetic rows; metrics describe performance on this synthetic dataset only.",
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("\nURBAN HEAT AI — TRAINING COMPLETE")
    print("=" * 38)
    print(f"Rows: {len(df)} | Train: {len(X_train)} | Test: {len(X_test)}")
    print(f"Features: {len(FEATURES)}")
    print(f"MAE : {mae:.3f} °C")
    print(f"RMSE: {rmse:.3f} °C")
    print(f"R²  : {r2:.3f}")
    print(f"Model saved: {MODEL_PATH.relative_to(ROOT)}")
    print(f"Metrics saved: {METRICS_PATH.relative_to(ROOT)}")
    print("\nReminder: these results apply to synthetic data, not real-world forecast accuracy.")


if __name__ == "__main__":
    main()
