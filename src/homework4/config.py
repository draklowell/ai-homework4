"""Constants shared by every experiment."""

from pathlib import Path

MODEL_NAMES = {
    "gemma": "google/gemma-3-4b-it",
    "mamay": "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0",
}
SEED = 2026

RAW_DIR = Path("data/raw")
LABELED_PATH = Path("data/labeled/train.parquet")
SPLITTED_DIR = Path("data/splitted")
PROMPTS_DIR = Path("prompts")
RESULTS_DIR = Path("results")
SYNTHETIC_DIR = Path("data/synthethic")
