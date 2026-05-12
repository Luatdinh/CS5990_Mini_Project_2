from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def ensure_directories(paths: list[Path]) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def choose_device() -> torch.device:
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def investment_signal(predicted_return: float) -> str:
    if predicted_return >= 0.08:
        return "Buy"
    if predicted_return >= 0.02:
        return "Hold"
    if predicted_return >= -0.05:
        return "Weak"
    return "Avoid"


def safe_directional_accuracy(y_true: pd.Series, y_pred: pd.Series) -> float:
    return float(((y_true > 0) == (y_pred > 0)).mean())
