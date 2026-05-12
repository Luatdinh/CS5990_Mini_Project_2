from __future__ import annotations

import argparse
import matplotlib.pyplot as plt
import pandas as pd

from src.config import (
    BATCH_SIZE,
    DATA_DIR,
    DROPOUT,
    EPOCHS,
    GRAD_CLIP,
    HIDDEN_SIZE,
    LEARNING_RATE,
    METRICS_DIR,
    MODELS_DIR,
    NUM_LAYERS,
    OUTPUTS_DIR,
    PLOTS_DIR,
    SEED,
    SEQUENCE_LENGTH,
    TRADING_HORIZONS,
    WEIGHT_DECAY,
)
from src.data_loader import load_stock_directory
from src.feature_engineering import add_features, add_targets, get_feature_columns
from src.modeling import time_split, train_single_horizon
from src.prediction import predict_latest_per_stock
from src.utils import choose_device, ensure_directories


HORIZON_ALIASES = {
    "day": "day",
    "1day": "day",
    "1-day": "day",
    "d": "day",
    "week": "week",
    "1week": "week",
    "1-week": "week",
    "w": "week",
    "month": "month",
    "1month": "month",
    "1-month": "month",
    "m": "month",
    "2month": "2month",
    "2months": "2month",
    "2-month": "2month",
    "3month": "3month",
    "3months": "3month",
    "3-month": "3month",
    "6month": "6month",
    "6months": "6month",
    "6-month": "6month",
    "year": "year",
    "1year": "year",
    "1-year": "year",
    "y": "year",
}


def normalize_horizons(raw_horizons: list[str]) -> list[str]:
    normalized: list[str] = []
    for item in raw_horizons:
        key = item.strip().lower().replace(" ", "")
        mapped = HORIZON_ALIASES.get(key)
        if mapped is None:
            raise ValueError(
                "Invalid horizon "
                f"'{item}'. Valid examples: day, week, month, 2month, 3month, 6month, year"
            )
        if mapped not in normalized:
            normalized.append(mapped)
    return normalized


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train stock forecasting LSTM regressors.")
    parser.add_argument(
        "--horizons",
        nargs="+",
        default=["day", "week", "month"],
        help="Examples: day week month year OR month OR 1day OR 1week OR 1month OR 1year",
    )
    parser.add_argument("--sequence_length", type=int, default=SEQUENCE_LENGTH)
    parser.add_argument("--hidden_size", type=int, default=HIDDEN_SIZE)
    parser.add_argument("--num_layers", type=int, default=NUM_LAYERS)
    parser.add_argument("--dropout", type=float, default=DROPOUT)
    parser.add_argument("--learning_rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--weight_decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--grad_clip", type=float, default=GRAD_CLIP)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def save_prediction_plot(pred_df: pd.DataFrame, plot_path, requested_horizons: list[str]) -> None:
    if pred_df.empty:
        return

    plot_horizon = "month" if "month" in requested_horizons else requested_horizons[0]
    pred_col = f"pred_{plot_horizon}"

    if pred_col not in pred_df.columns:
        return

    plot_df = pred_df.dropna(subset=[pred_col]).copy().head(30)
    if plot_df.empty:
        return

    plt.figure(figsize=(12, 6))
    plt.bar(plot_df["ticker"], plot_df[pred_col])
    plt.title(f"Predicted {plot_horizon.title()} Return by Ticker (Top 30)")
    plt.xlabel("Ticker")
    plt.ylabel("Predicted Return")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()


def main() -> None:
    args = parse_args()
    requested_horizons = normalize_horizons(args.horizons)
    device = choose_device()

    ensure_directories([MODELS_DIR, OUTPUTS_DIR, METRICS_DIR, PLOTS_DIR])

    print(f"Using device: {device}")
    print("Loading stock files...")
    raw_df = load_stock_directory(DATA_DIR)
    print(f"Loaded {len(raw_df):,} rows across {raw_df['ticker'].nunique()} tickers.")

    print("Building features and targets...")
    feature_df = add_features(raw_df)
    modeling_df = add_targets(feature_df)
    feature_columns = get_feature_columns()

    print("Splitting dataset by time...")
    train_df, valid_df, test_df = time_split(modeling_df)

    metrics_records = []
    for horizon_name in requested_horizons:
        target_col = f"target_{horizon_name}"
        print(f"Training LSTM for {horizon_name} horizon...")
        metrics = train_single_horizon(
            train_df=train_df,
            valid_df=valid_df,
            test_df=test_df,
            feature_cols=feature_columns,
            target_col=target_col,
            model_output_path=MODELS_DIR / f"model_{horizon_name}.pt",
            preprocessing_output_path=MODELS_DIR / f"preprocess_{horizon_name}.joblib",
            sequence_length=args.sequence_length,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            dropout=args.dropout,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            batch_size=args.batch_size,
            epochs=args.epochs,
            grad_clip=args.grad_clip,
            device=device,
            seed=args.seed,
        )
        metrics_records.append(metrics)

    metrics_df = pd.DataFrame(metrics_records)
    metrics_path = METRICS_DIR / "model_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)
    print(f"Saved metrics to {metrics_path}")

    predictions_df = predict_latest_per_stock(
        feature_df=feature_df,
        models_dir=MODELS_DIR,
        requested_horizons=requested_horizons,
        sequence_length=args.sequence_length,
        device=device,
    )
    predictions_path = OUTPUTS_DIR / "predictions.csv"
    predictions_df.to_csv(predictions_path, index=False)
    print(f"Saved latest predictions to {predictions_path}")

    plot_path = PLOTS_DIR / "predicted_returns.png"
    save_prediction_plot(predictions_df, plot_path, requested_horizons)
    print(f"Saved plot to {plot_path}")

    print("\nTop predictions:")
    print(predictions_df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
