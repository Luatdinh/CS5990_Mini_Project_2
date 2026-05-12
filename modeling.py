from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src.config import SEED
from src.utils import safe_directional_accuracy, seed_everything


class SequencePreprocessor:
    def __init__(self) -> None:
        self.pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )

    def fit(self, X_sequences: np.ndarray) -> "SequencePreprocessor":
        flat = X_sequences.reshape(-1, X_sequences.shape[-1])
        self.pipeline.fit(flat)
        return self

    def transform(self, X_sequences: np.ndarray) -> np.ndarray:
        if X_sequences.size == 0:
            return X_sequences.astype(np.float32)
        n_samples, seq_len, n_features = X_sequences.shape
        flat = X_sequences.reshape(-1, n_features)
        flat_scaled = self.pipeline.transform(flat)
        return flat_scaled.reshape(n_samples, seq_len, n_features).astype(np.float32, copy=False)


class LSTMRegressor(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=lstm_dropout,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (h_n, _) = self.lstm(x)
        last_hidden = h_n[-1]
        out = self.head(last_hidden)
        return out.squeeze(-1)


def time_split(df: pd.DataFrame, train_ratio: float = 0.7, valid_ratio: float = 0.15):
    unique_dates = sorted(pd.to_datetime(df["Date"]).dropna().unique())
    n_dates = len(unique_dates)

    train_end_idx = int(n_dates * train_ratio)
    valid_end_idx = int(n_dates * (train_ratio + valid_ratio))

    train_dates = unique_dates[:train_end_idx]
    valid_dates = unique_dates[train_end_idx:valid_end_idx]
    test_dates = unique_dates[valid_end_idx:]

    train_df = df[df["Date"].isin(train_dates)].copy()
    valid_df = df[df["Date"].isin(valid_dates)].copy()
    test_df = df[df["Date"].isin(test_dates)].copy()

    return train_df, valid_df, test_df


def _clean_group_for_sequences(group: pd.DataFrame, feature_cols: list[str], target_col: str | None) -> pd.DataFrame:
    needed_cols = ["ticker", "Date"] + feature_cols
    if target_col is not None:
        needed_cols.append(target_col)

    clean = group[needed_cols].replace([np.inf, -np.inf], np.nan).dropna().copy()
    clean = clean.sort_values("Date").reset_index(drop=True)
    return clean


def build_sequence_dataset(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    sequence_length: int,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    sequences: list[np.ndarray] = []
    targets: list[float] = []
    meta_rows: list[dict[str, Any]] = []

    for ticker, group in df.groupby("ticker", sort=False):
        clean = _clean_group_for_sequences(group, feature_cols, target_col)
        if len(clean) < sequence_length:
            continue

        feature_matrix = clean[feature_cols].to_numpy(dtype=np.float32)
        target_array = clean[target_col].to_numpy(dtype=np.float32)

        for end_idx in range(sequence_length - 1, len(clean)):
            seq = feature_matrix[end_idx - sequence_length + 1 : end_idx + 1].copy()
            target = float(target_array[end_idx])
            row = clean.iloc[end_idx]
            sequences.append(seq)
            targets.append(target)
            meta_rows.append(
                {
                    "ticker": ticker,
                    "Date": row["Date"],
                    "target": target,
                }
            )

    X = np.stack(sequences).astype(np.float32) if sequences else np.empty((0, sequence_length, len(feature_cols)), dtype=np.float32)
    y = np.asarray(targets, dtype=np.float32) if targets else np.empty((0,), dtype=np.float32)
    meta_df = pd.DataFrame(meta_rows)
    return X, y, meta_df


def build_latest_sequence_dataset(
    df: pd.DataFrame,
    feature_cols: list[str],
    sequence_length: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    latest_meta: list[dict[str, Any]] = []
    latest_sequences: list[np.ndarray] = []

    for ticker, group in df.groupby("ticker", sort=False):
        clean = _clean_group_for_sequences(group, feature_cols, None)
        if len(clean) < sequence_length:
            continue

        seq = clean[feature_cols].to_numpy(dtype=np.float32)[-sequence_length:].copy()
        row = clean.iloc[-1]
        latest_sequences.append(seq)
        latest_meta.append(
            {
                "ticker": ticker,
                "Date": row["Date"],
                "Close": float(group.sort_values("Date").iloc[-1]["Close"]),
            }
        )

    latest_df = pd.DataFrame(latest_meta)
    X_latest = np.stack(latest_sequences).astype(np.float32) if latest_sequences else np.empty((0, sequence_length, len(feature_cols)), dtype=np.float32)
    return latest_df, X_latest


def _make_loader(X: np.ndarray, y: np.ndarray | None, batch_size: int, shuffle: bool, device: torch.device) -> DataLoader:
    if y is None:
        dataset = TensorDataset(torch.from_numpy(X))
    else:
        dataset = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )


def _predict_scaled(model: LSTMRegressor, X: np.ndarray, batch_size: int, device: torch.device) -> np.ndarray:
    if len(X) == 0:
        return np.empty((0,), dtype=np.float32)

    loader = _make_loader(X, None, batch_size=batch_size, shuffle=False, device=device)
    preds: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for (xb,) in loader:
            xb = xb.to(device)
            pred = model(xb).detach().cpu().numpy()
            preds.append(pred)
    return np.concatenate(preds).astype(np.float32)


def _inverse_target(target_scaler: StandardScaler, arr: np.ndarray) -> np.ndarray:
    return target_scaler.inverse_transform(arr.reshape(-1, 1)).ravel()


def train_single_horizon(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    model_output_path: Path,
    preprocessing_output_path: Path,
    sequence_length: int,
    hidden_size: int,
    num_layers: int,
    dropout: float,
    learning_rate: float,
    weight_decay: float,
    batch_size: int,
    epochs: int,
    grad_clip: float,
    device: torch.device,
    seed: int = SEED,
) -> dict:
    seed_everything(seed)

    X_train_raw, y_train_raw, _ = build_sequence_dataset(train_df, feature_cols, target_col, sequence_length)
    X_valid_raw, y_valid_raw, _ = build_sequence_dataset(valid_df, feature_cols, target_col, sequence_length)
    X_test_raw, y_test_raw, _ = build_sequence_dataset(test_df, feature_cols, target_col, sequence_length)

    if len(X_train_raw) == 0:
        raise ValueError(f"No usable training sequences for target '{target_col}'")
    if len(X_valid_raw) == 0:
        raise ValueError(f"No usable validation sequences for target '{target_col}'")
    if len(X_test_raw) == 0:
        raise ValueError(f"No usable test sequences for target '{target_col}'")

    preprocessor = SequencePreprocessor().fit(X_train_raw)
    X_train = preprocessor.transform(X_train_raw)
    X_valid = preprocessor.transform(X_valid_raw)
    X_test = preprocessor.transform(X_test_raw)

    target_scaler = StandardScaler()
    y_train = target_scaler.fit_transform(y_train_raw.reshape(-1, 1)).ravel().astype(np.float32)
    y_valid = target_scaler.transform(y_valid_raw.reshape(-1, 1)).ravel().astype(np.float32)
    y_test = target_scaler.transform(y_test_raw.reshape(-1, 1)).ravel().astype(np.float32)

    model = LSTMRegressor(
        input_size=X_train.shape[-1],
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)

    train_loader = _make_loader(X_train, y_train, batch_size=batch_size, shuffle=True, device=device)
    valid_loader = _make_loader(X_valid, y_valid, batch_size=batch_size, shuffle=False, device=device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()

    best_valid_loss = float("inf")
    best_state = None
    patience = 5
    patience_count = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()
            running_loss += float(loss.detach().item()) * len(xb)

        model.eval()
        valid_running_loss = 0.0
        with torch.no_grad():
            for xb, yb in valid_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                pred = model(xb)
                loss = loss_fn(pred, yb)
                valid_running_loss += float(loss.detach().item()) * len(xb)

        train_loss = running_loss / max(1, len(X_train))
        valid_loss = valid_running_loss / max(1, len(X_valid))
        print(f"[{target_col}] Epoch {epoch:02d}/{epochs:02d} - train_loss={train_loss:.6f} valid_loss={valid_loss:.6f}")

        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= patience:
                print(f"[{target_col}] Early stopping at epoch {epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    valid_pred_scaled = _predict_scaled(model, X_valid, batch_size=batch_size, device=device)
    test_pred_scaled = _predict_scaled(model, X_test, batch_size=batch_size, device=device)

    valid_pred = _inverse_target(target_scaler, valid_pred_scaled)
    test_pred = _inverse_target(target_scaler, test_pred_scaled)

    metrics = {
        "target": target_col,
        "train_sequences": len(X_train),
        "valid_sequences": len(X_valid),
        "test_sequences": len(X_test),
        "valid_mae": float(mean_absolute_error(y_valid_raw, valid_pred)),
        "valid_rmse": float(np.sqrt(mean_squared_error(y_valid_raw, valid_pred))),
        "valid_r2": float(r2_score(y_valid_raw, valid_pred)),
        "valid_directional_accuracy": safe_directional_accuracy(pd.Series(y_valid_raw), pd.Series(valid_pred)),
        "test_mae": float(mean_absolute_error(y_test_raw, test_pred)),
        "test_rmse": float(np.sqrt(mean_squared_error(y_test_raw, test_pred))),
        "test_r2": float(r2_score(y_test_raw, test_pred)),
        "test_directional_accuracy": safe_directional_accuracy(pd.Series(y_test_raw), pd.Series(test_pred)),
    }

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_size": X_train.shape[-1],
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "dropout": dropout,
            "sequence_length": sequence_length,
            "target_column": target_col,
            "feature_columns": feature_cols,
        },
        model_output_path,
    )

    joblib.dump(
        {
            "preprocessor": preprocessor,
            "target_scaler": target_scaler,
            "feature_columns": feature_cols,
            "target_column": target_col,
            "sequence_length": sequence_length,
        },
        preprocessing_output_path,
    )

    return metrics
