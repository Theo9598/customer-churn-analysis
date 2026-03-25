from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from preprocess import clean_churn_data, get_column_groups, get_feature_target_split, load_churn_data


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_columns, categorical_columns = get_column_groups(X)

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_columns),
            ("cat", categorical_transformer, categorical_columns),
        ]
    )


def evaluate_model(y_true: pd.Series, y_pred: pd.Series, y_prob: pd.Series) -> dict[str, float]:
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_true, y_prob), 4),
    }


def extract_feature_importance(
    pipeline: Pipeline,
    preprocessor: ColumnTransformer,
    model_name: str,
    top_n: int = 15,
) -> pd.DataFrame:
    feature_names = preprocessor.get_feature_names_out()
    model = pipeline.named_steps["model"]

    if model_name == "logistic_regression":
        importance = model.coef_[0]
        scores = abs(importance)
    else:
        scores = model.feature_importances_

    feature_df = pd.DataFrame(
        {"feature": feature_names, "importance": scores}
    ).sort_values("importance", ascending=False)

    return feature_df.head(top_n)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    results_dir = project_root / "outputs" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_churn_data()
    df = clean_churn_data(raw_df)
    X, y = get_feature_target_split(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "logistic_regression": LogisticRegression(max_iter=1000),
        "random_forest": RandomForestClassifier(
            n_estimators=300, random_state=42, class_weight="balanced"
        ),
    }

    trained_pipelines: dict[str, Pipeline] = {}
    metrics: dict[str, dict[str, float]] = {}

    for model_name, model in models.items():
        preprocessor = build_preprocessor(X_train)
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model),
            ]
        )
        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]

        trained_pipelines[model_name] = pipeline
        metrics[model_name] = evaluate_model(y_test, y_pred, y_prob)

    best_model_name = max(metrics, key=lambda name: metrics[name]["roc_auc"])
    best_pipeline = trained_pipelines[best_model_name]
    fitted_preprocessor = best_pipeline.named_steps["preprocessor"]

    feature_importance = extract_feature_importance(
        pipeline=best_pipeline,
        preprocessor=fitted_preprocessor,
        model_name=best_model_name,
    )

    metrics_output = {
        "best_model": best_model_name,
        "metrics": metrics,
    }

    (results_dir / "model_metrics.json").write_text(
        json.dumps(metrics_output, indent=2),
        encoding="utf-8",
    )
    feature_importance.to_csv(results_dir / "feature_importance.csv", index=False)

    print(json.dumps(metrics_output, indent=2))
    print(f"Saved metrics to: {results_dir / 'model_metrics.json'}")
    print(f"Saved feature importance to: {results_dir / 'feature_importance.csv'}")


if __name__ == "__main__":
    main()
