import os

# Model Paths / Identifiers
SMALL_MODEL_ID = "google/gemma-3-270m" # Placeholder
LARGE_MODEL_ID = "google/gemma-3-1b"   # Placeholder

# Data Paths
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../data")
RAW_DATA_PATH = os.path.join(DATA_DIR, "arc_easy.csv")

# Router Config
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
ROUTER_MODEL_PATH = os.path.join(DATA_DIR, "gnn_router.pt")

# API Config
API_HOST = "0.0.0.0"
API_PORT = 8000
