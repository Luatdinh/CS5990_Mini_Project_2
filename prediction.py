from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from pandas.tseries.offsets import BDay

from src.config import TRADING_HORIZONS
from src.modeling import LSTMRegressor, build_latest_sequence_dataset
from src.utils import investment_signal


def _target_date_column_name(horizon_name: str) -> str:
    return f"target_{horizon_name}_date"


def add_target_dates(output: pd.DataFrame, requested_horizons: list[str]) -> pd.DataFrame:
    output = output.copy()
    base_date = pd.to_datetime(output["start_date"])

    for horizon_name in requested_horizons:
        col_name = f"pred_{horizon_name}"
        if col_name in output.columns:
            output[_target_date_column_name(horizon_name)] = base_date + BDay(TRADING_HORIZONS[horizon_name])

    date_cols = ["start_date"] + [_target_date_column_name(h) for h in requested_horizons]
    for col in date_cols:
        if col in output.columns:
            output[col] = pd.to_datetime(output[col], errors="coerce").dt.strftime("%Y-%m-%d")

    return output


def reorder_columns(output: pd.DataFrame, requested_horizons: list[str]) -> pd.DataFrame:
    desired_order = ["ticker", "start_date"]

    for horizon_name in requested_horizons:
        date_col = _target_date_column_name(horizon_name)
        if date_col in output.columns:
            desired_order.append(date_col)

    desired_order.append("latest_close")

    for horizon_name in requested_horizons:
        pred_col = f"pred_{horizon_name}"
        if pred_col in output.columns:
            desired_order.append(pred_col)

    if "signal" in output.columns:
        desired_order.append("signal")

    existing_cols = [col for col in desired_order if col in output.columns]
    remaining_cols = [col for col in output.columns if col not in existing_cols]
    return output[existing_cols + remaining_cols]


def build_signal(output: pd.DataFrame, requested_horizons: list[str]) -> pd.DataFrame:
    output = output.copy()

    if "pred_month" in output.columns:
        output["signal"] = output["pred_month"].apply(
            lambda x: investment_signal(x) if pd.notna(x) else "Insufficient Data"
        )
        return output

    if len(requested_horizons) == 1:
        pred_col = f"pred_{requested_horizons[0]}"
        if pred_col in output.columns:
            output["signal"] = output[pred_col].apply(
                lambda x: investment_signal(x) if pd.notna(x) else "Insufficient Data"
            )
            return output

    pred_cols = [f"pred_{h}" for h in requested_horizons if f"pred_{h}" in output.columns]
    if pred_cols:
        output["signal_score"] = output[pred_cols].mean(axis=1, skipna=True)
        output["signal"] = output["signal_score"].apply(
            lambda x: investment_signal(x) if pd.notna(x) else "Insufficient Data"
        )
        output = output.drop(columns=["signal_score"])

    return output


def _predict_one_horizon(
    feature_df: pd.DataFrame,
    models_dir: Path,
    horizon_name: str,
    sequence_length: int,
    device: torch.device,
) -> pd.DataFrame:
    model_path = models_dir / f"model_{horizon_name}.pt"
    preprocess_path = models_dir / f"preprocess_{horizon_name}.joblib"
    pred_col = f"pred_{horizon_name}"

    if not model_path.exists() or not preprocess_path.exists():
        return pd.DataFrame(columns=["ticker", pred_col])

    prep_payload = joblib.load(preprocess_path)
    preprocessor = prep_payload["preprocessor"]
    target_scaler = prep_payload["target_scaler"]
    feature_columns = prep_payload["feature_columns"]

    latest_rows, X_latest_raw = build_latest_sequence_dataset(feature_df, feature_columns, sequence_length)
    if latest_rows.empty or X_latest_raw.size == 0:
        return pd.DataFrame(columns=["ticker", pred_col])

    X_latest = preprocessor.transform(X_latest_raw)

    checkpoint = torch.load(model_path, map_location=device)
    model = LSTMRegressor(
        input_size=checkpoint["input_size"],
        hidden_size=checkpoint["hidden_size"],
        num_layers=checkpoint["num_layers"],
        dropout=checkpoint["dropout"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with torch.no_grad():
        xb = torch.from_numpy(X_latest).to(device)
        pred_scaled = model(xb).detach().cpu().numpy().reshape(-1, 1)

    preds = target_scaler.inverse_transform(pred_scaled).ravel()
    out = latest_rows[["ticker"]].copy()
    out[pred_col] = preds
    return out


def predict_latest_per_stock(
    feature_df: pd.DataFrame,
    models_dir: Path,
    requested_horizons: list[str],
    sequence_length: int,
    device: torch.device,
) -> pd.DataFrame:
    latest_rows = feature_df.sort_values(["ticker", "Date"]).groupby("ticker").tail(1).copy()

    output = latest_rows[["ticker", "Date", "Close"]].rename(
        columns={"Date": "start_date", "Close": "latest_close"}
    ).copy()

    for horizon_name in requested_horizons:
        horizon_pred = _predict_one_horizon(
            feature_df=feature_df,
            models_dir=models_dir,
            horizon_name=horizon_name,
            sequence_length=sequence_length,
            device=device,
        )
        pred_col = f"pred_{horizon_name}"
        output = output.merge(horizon_pred, on="ticker", how="left") if not horizon_pred.empty else output.assign(**{pred_col: np.nan})

    output = add_target_dates(output, requested_horizons)
    output = build_signal(output, requested_horizons)
    output = reorder_columns(output, requested_horizons)

    sort_col = (
        f"pred_{requested_horizons[0]}"
        if len(requested_horizons) == 1
        else ("pred_month" if "month" in requested_horizons and "pred_month" in output.columns else "ticker")
    )
    ascending = sort_col == "ticker"

    return output.sort_values(sort_col, ascending=ascending, na_position="last").reset_index(drop=True)
