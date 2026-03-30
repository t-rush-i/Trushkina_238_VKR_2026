from __future__ import annotations

import argparse
from pathlib import Path

from anomalydet.baseline import build_baseline_model, fit_on_normal_rows, predict_scores
from anomalydet.metrics import classification_metrics
from anomalydet.skab import DEFAULT_SPLIT, load_skab_dataset, split_by_source


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate an IsolationForest baseline on SKAB.")
    parser.add_argument("--contamination", type=float, default=0.05, help="Expected anomaly fraction for IsolationForest.")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/skab_predictions.csv"),
        help="Where to write row-level predictions.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    df = load_skab_dataset()
    train_df, test_df = split_by_source(df, DEFAULT_SPLIT)

    model = build_baseline_model(
        random_state=args.random_state,
        contamination=args.contamination,
    )
    fit_on_normal_rows(model, train_df)
    predictions = predict_scores(model, test_df)

    metrics = classification_metrics(
        predictions["anomaly"],
        predictions["prediction"],
        predictions["score"],
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output, index=False)

    print("Train sources:", ", ".join(DEFAULT_SPLIT.train_sources))
    print("Test sources:", ", ".join(DEFAULT_SPLIT.test_sources))
    print("Rows:", len(predictions))
    for key, value in metrics.items():
        print(f"{key}: {value}")
    print(f"Saved predictions to: {args.output}")


if __name__ == "__main__":
    main()
