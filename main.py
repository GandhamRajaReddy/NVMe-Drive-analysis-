import os
import random
import numpy as np
import hashlib

from src.data.load_data import load_data
from src.data.preprocess import preprocess
from src.data.feature_engineering import feature_engineering
from src.models.train_model import train_model
from config import DATASET_PATH, RANDOM_SEED


def set_seed(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)

def compute_file_hash(filepath):
    hasher = hashlib.sha256()
    with open(filepath, 'rb') as f:
        buf = f.read()
        hasher.update(buf)
    return hasher.hexdigest()

def main():
    set_seed(RANDOM_SEED)

    # Version Tracking
    dataset_hash = compute_file_hash(DATASET_PATH)
    print(f"Dataset SHA256: {dataset_hash}")

    # Load
    df = load_data(DATASET_PATH)

    # Train model (preprocessing is handled natively inside train_model)
    train_model(df, dataset_hash=dataset_hash)

    print("\n[SUCCESS] Pipeline completed successfully!")


if __name__ == "__main__":
    main()