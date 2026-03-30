from __future__ import annotations

import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from anomalydet.skab import feature_columns


def build_baseline_model(random_state: int = 42, contamination: float = 0.05) -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "detector",
                IsolationForest(
                    n_estimators=300,
                    contamination=contamination,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def fit_on_normal_rows(model: Pipeline, train_df: pd.DataFrame) -> Pipeline:
    train_normal = train_df[train_df["anomaly"] == 0].copy()
    cols = feature_columns(train_df)
    model.fit(train_normal[cols])
    return model


def predict_scores(model: Pipeline, df: pd.DataFrame) -> pd.DataFrame:
    cols = feature_columns(df)
    scores = -model.decision_function(df[cols])
    raw_pred = model.predict(df[cols])
    pred = (raw_pred == -1).astype(int)
    result = df[["datetime", "source", "anomaly", "changepoint"]].copy()
    result["score"] = scores
    result["prediction"] = pred
    return result

