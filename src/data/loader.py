import pandas as pd
from typing import Tuple, List, Optional
import os
import requests
import zipfile
import io
import json

class DataLoader:
    """
    Handles loading and preprocessing of the ARC-Easy dataset.
    """
    def __init__(self, data_path: str):
        self.data_path = data_path

    def download_data(self, url: str = "https://s3-us-west-2.amazonaws.com/ai2-website/data/ARC-V1-Feb2018.zip"):
        """
        Downloads the ARC-Easy dataset if it doesn't exist.

        Steps:
        1. Download zip
        2. Extract ARC-Easy-Train.jsonl
        3. Parse first 500 examples
        4. Format as standardized DataFrame
        5. Save to self.data_path (CSV)
        """
        if os.path.exists(self.data_path):
            print(f"Data already exists at {self.data_path}")
            return

        print(f"Downloading data from {url}...")
        try:
            r = requests.get(url)
            r.raise_for_status()
            z = zipfile.ZipFile(io.BytesIO(r.content))
        except Exception as e:
            print(f"Failed to download or unzip data: {e}")
            raise

        # Target file inside the zip
        target_file = "ARC-V1-Feb2018-2/ARC-Easy/ARC-Easy-Train.jsonl"

        if target_file not in z.namelist():
             # Fallback: search for the file if path structure differs
            found = False
            for file in z.namelist():
                if "ARC-Easy-Train.jsonl" in file:
                    target_file = file
                    found = True
                    break
            if not found:
                raise FileNotFoundError(f"Could not find ARC-Easy-Train.jsonl in zip archive.")

        print(f"Extracting and processing {target_file}...")

        data_rows = []
        with z.open(target_file) as f:
            # We only want the first 500 examples
            for i, line in enumerate(f):
                if i >= 500:
                    break

                try:
                    entry = json.loads(line.decode('utf-8'))

                    # Extract fields
                    q_id = entry.get('id', '')
                    stem = entry.get('question', {}).get('stem', '')
                    choices = entry.get('question', {}).get('choices', [])
                    answer_key = entry.get('answerKey', '')

                    # Format text: "Question? (A) Choice A (B) Choice B ..."
                    formatted_text = stem
                    for choice in choices:
                        label = choice.get('label', '')
                        text = choice.get('text', '')
                        formatted_text += f" ({label}) {text}"

                    data_rows.append({
                        "id": q_id,
                        "text": formatted_text,
                        "answer": answer_key
                    })
                except json.JSONDecodeError:
                    print(f"Skipping line {i}: Invalid JSON")
                    continue

        # Create DataFrame
        df = pd.DataFrame(data_rows)

        # Ensure directory exists
        os.makedirs(os.path.dirname(self.data_path), exist_ok=True)

        # Save to CSV
        print(f"Saving {len(df)} examples to {self.data_path}...")
        df.to_csv(self.data_path, index=False)
        print("Data download and processing complete.")

    def load_data(self) -> pd.DataFrame:
        """
        Loads the dataset into a pandas DataFrame.
        """
        if not os.path.exists(self.data_path):
            # Attempt to download if not found, or raise error?
            # The prompt implies running download separately, but auto-download is safer.
            # However, standard practice often separates download.
            # Given the error message in original code, I'll keep the raise but maybe hint to run download.
            raise FileNotFoundError(f"Data file not found at {self.data_path}. Run download_data() first.")

        return pd.read_csv(self.data_path)

    def preprocess_queries(self, queries: List[str]) -> List[str]:
        """
        Clean and preprocess queries before embedding.
        Standard whitespace cleaning.
        """
        # Standard whitespace stripping is sufficient per requirements.
        return [q.strip() for q in queries]

if __name__ == "__main__":
    # Example usage
    # This block allows running the file directly to test the loader
    try:
        # Try to import config if running from root
        from src.config import RAW_DATA_PATH
    except ImportError:
        # Fallback if running as script
        RAW_DATA_PATH = "data/arc_easy.csv"

    loader = DataLoader(RAW_DATA_PATH)
    loader.download_data()
    df = loader.load_data()
    print(df.head())
    print(f"Total rows: {len(df)}")
