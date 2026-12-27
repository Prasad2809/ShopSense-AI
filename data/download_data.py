"""The supplied dataset is already included. This script validates its presence."""
from src.data import load_data

if __name__ == "__main__":
    df = load_data()
    print(f"Dataset ready: {df.shape[0]} rows, {df.shape[1]} columns")
