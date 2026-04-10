import pandas as pd
from pathlib import Path


def load_data(file_path: str) -> pd.DataFrame:
    """
    Load NVMe dataset from CSV file.

    Args:
        file_path (str): Path to dataset

    Returns:
        pd.DataFrame: Loaded dataset
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {file_path}")

    try:
        df = pd.read_csv(path)
    except Exception as e:
        raise RuntimeError(f"Error reading CSV: {e}")

    if df.empty:
        raise ValueError("Loaded dataset is empty")

    return df