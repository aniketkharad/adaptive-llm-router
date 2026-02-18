import pandas as pd
from typing import Tuple, List, Optional
import os
import requests

class DataLoader:
    """
    Handles loading and preprocessing of the ARC-Easy dataset.
    """
    def __init__(self, data_path: str):
        self.data_path = data_path

    def download_data(self, url: str = "https://ai2-public-datasets.s3.amazonaws.com/arc/ARC-V1-Feb2018-2.zip"):
        """
        Downloads the ARC-Easy dataset if it doesn't exist.

        TODO: Implement the logic to download and unzip the dataset from the given URL.
        TODO: Process the JSONL/CSV files into a standardized DataFrame format.
        """
        if os.path.exists(self.data_path):
            print(f"Data already exists at {self.data_path}")
            return

        print(f"Downloading data from {url}...")
        # Placeholder for download logic
        # 1. Download zip
        # 2. Extract
        # 3. Parse ARC-Easy-Train.jsonl or similar
        # 4. Save to self.data_path (e.g., as CSV)
        pass

    def load_data(self) -> pd.DataFrame:
        """
        Loads the dataset into a pandas DataFrame.
        """
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Data file not found at {self.data_path}. Run download_data() first.")

        return pd.read_csv(self.data_path)

    def preprocess_queries(self, queries: List[str]) -> List[str]:
        """
        Clean and preprocess queries before embedding.

        TODO: specific preprocessing steps (lowercase, remove special chars, etc.)
        """
        return [q.strip() for q in queries]

if __name__ == "__main__":
    # Example usage
    from src.config import RAW_DATA_PATH
    loader = DataLoader(RAW_DATA_PATH)
    # loader.download_data()
    # df = loader.load_data()
    # print(df.head())
