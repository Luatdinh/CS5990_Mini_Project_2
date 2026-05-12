from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "raw"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
METRICS_DIR = OUTPUTS_DIR / "metrics"
PLOTS_DIR = OUTPUTS_DIR / "plots"

BUY_THRESHOLD = 0.08
HOLD_THRESHOLD = 0.02
WEAK_THRESHOLD = -0.05

TRADING_HORIZONS = {
    "day": 1,
    "week": 5,
    "month": 21,
    "2month": 42,
    "3month": 63,
    "6month": 126,
    "year": 252,
}

RAW_COLUMNS = ["Date", "Open", "High", "Low", "Close", "Volume", "OpenInt"]
SEED = 42
SEQUENCE_LENGTH = 20
HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.2
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 256
EPOCHS = 10
GRAD_CLIP = 1.0
