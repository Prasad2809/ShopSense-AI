import logging
import pandas as pd
from src.config import DATA_PATH, EXPECTED_COLUMNS, TARGET

logger = logging.getLogger(__name__)

def load_data(path=DATA_PATH) -> pd.DataFrame:
    """Load the supplied session CSV and validate its schema."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path)
    missing = sorted(set(EXPECTED_COLUMNS) - set(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if df[TARGET].isna().any():
        raise ValueError("Target column Converted contains missing values.")
    if not set(df[TARGET].unique()).issubset({0, 1}):
        raise ValueError("Converted must contain only 0 and 1.")
    logger.info("Loaded %s rows and %s columns", *df.shape)
    return df[EXPECTED_COLUMNS].copy()
