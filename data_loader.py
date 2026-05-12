from __future__ import annotations

import glob
import os
from pathlib import Path

import pandas as pd
from pandas.errors import EmptyDataError

REQUIRED_COLUMNS = {"Date", "Open", "High", "Low", "Close", "Volume"}


def _try_read_csv(file_path: str | Path, sep: str | None) -> pd.DataFrame:
    return pd.read_csv(
        file_path,
        sep=sep,
        engine="python",
        on_bad_lines="skip",
    )


def load_single_stock_file(file_path: str | Path) -> pd.DataFrame | None:
    try:
        if os.path.getsize(file_path) == 0:
            print(f"Skipping empty file: {file_path}")
            return None

        df = None
        last_error: Exception | None = None
        for sep in [",", "\t", None]:
            try:
                candidate = _try_read_csv(file_path, sep)
                if REQUIRED_COLUMNS.issubset(set(candidate.columns)):
                    df = candidate
                    break
            except Exception as exc:
                last_error = exc

        if df is None:
            raise ValueError(f"missing required columns or unreadable format ({last_error})")

        if df.empty:
            print(f"Skipping blank file: {file_path}")
            return None

        ticker = Path(file_path).stem.split(".")[0].upper()
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        for col in ["Open", "High", "Low", "Close", "Volume"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df = df.dropna(subset=["Date", "Open", "High", "Low", "Close", "Volume"]).copy()
        df = df[(df["Open"] > 0) & (df["High"] > 0) & (df["Low"] > 0) & (df["Close"] > 0)]
        df = df.sort_values("Date").drop_duplicates(subset="Date").reset_index(drop=True)
        df["ticker"] = ticker
        return df

    except EmptyDataError:
        print(f"Skipping unreadable empty CSV: {file_path}")
        return None
    except Exception as exc:
        print(f"Skipping bad file: {file_path} ({exc})")
        return None


def load_stock_directory(data_dir: str | Path) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(str(data_dir), "*.txt")) + glob.glob(os.path.join(str(data_dir), "*.TXT")))
    frames: list[pd.DataFrame] = []

    for file_path in files:
        df = load_single_stock_file(file_path)
        if df is not None and not df.empty:
            frames.append(df)

    if not frames:
        raise ValueError("No valid stock files were loaded from data/raw")

    return pd.concat(frames, ignore_index=True)
