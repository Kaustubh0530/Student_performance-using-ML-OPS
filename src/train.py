"""Train and compare Random Forest models; log experiments to MLflow."""
from pathlib import Path
import json

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from joblib import dump
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "StudentsPerformance.csv"
MODEL_DIR = ROOT / "models"
TARGET = "writing score"
RANDOM_STATE = 42

def build_pipeline(params, categorical, numerical):
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    numerical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    preprocessing = ColumnTransformer([
        ("categorical", categorical_pipe, categorical),
        ("numerical", numerical_pipe, numerical),
    ])
    return Pipeline([
        ("preprocessing", preprocessing),
        ("model", RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1, **params)),
    ])

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    data = pd.read_csv(DATA_PATH)
    if TARGET not in data.columns:
        raise ValueError(f"Target column '{TARGET}' was not found.")
    if data[TARGET].isna().all():
        raise ValueError("Target column contains no usable values.")

    X = data.drop(columns=[TARGET])
    y = data[TARGET]
    categorical = [ col for col in X.columns if pd.api.types.is_string_dtype(X[col])
    or isinstance(X[col].dtype, pd.CategoricalDtype)]
    numerical = X.select_dtypes(include=["number"]).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )

    configurations = [
        {"n_estimators": 100, "max_depth": None, "min_samples_split": 2, "min_samples_leaf": 1},
        {"n_estimators": 200, "max_depth": 10, "min_samples_split": 2, "min_samples_leaf": 1},
        {"n_estimators": 300, "max_depth": 15, "min_samples_split": 4, "min_samples_leaf": 2},
    ]

    MODEL_DIR.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("Student-Writing-Score-Prediction")

    best_mae = float("inf")
    best_pipeline = None
    best_result = None

    for index, params in enumerate(configurations, start=1):
        pipeline = build_pipeline(params, categorical, numerical)
        with mlflow.start_run(run_name=f"random-forest-config-{index}"):
            pipeline.fit(X_train, y_train)
            predictions = pipeline.predict(X_test)
            metrics = {
                "mae": float(mean_absolute_error(y_test, predictions)),
                "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
                "r2": float(r2_score(y_test, predictions)),
            }
            mlflow.log_params(params)
            mlflow.log_param("model", "RandomForestRegressor")
            mlflow.log_param("test_size", 0.20)
            mlflow.log_param("random_state", RANDOM_STATE)
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(pipeline,name="model",skops_trusted_types=["numpy.dtype","sklearn.tree._tree.Tree"]
)

            print(f"\nConfiguration {index}: {params}")
            print(f"MAE:  {metrics['mae']:.3f}")
            print(f"RMSE: {metrics['rmse']:.3f}")
            print(f"R2:   {metrics['r2']:.3f}")

            if metrics["mae"] < best_mae:
                best_mae = metrics["mae"]
                best_pipeline = pipeline
                best_result = {
                    "model": "RandomForestRegressor",
                    "target": TARGET,
                    "metrics": metrics,
                    "hyperparameters": params,
                    "test_size": 0.20,
                    "random_state": RANDOM_STATE,
                    "feature_columns": X.columns.tolist(),
                }

    model_path = MODEL_DIR / "student_performance_model.joblib"
    metrics_path = MODEL_DIR / "best_metrics.json"
    dump(best_pipeline, model_path)
    metrics_path.write_text(json.dumps(best_result, indent=4), encoding="utf-8")

    print("\nBest model saved to:", model_path)
    print("Best metrics saved to:", metrics_path)
    print("Best test MAE:", round(best_mae, 3))
    print("\nRun 'mlflow ui' from this project folder to compare experiments.")

if __name__ == "__main__":
    main()
