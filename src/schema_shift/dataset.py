"""Load the Spider training data, the schemas and the saved train/validation split."""

import json
from pathlib import Path

import pandas as pd

# src/schema_shift/dataset.py -> project root -> data/
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
SPIDER_DIR = DATA_DIR / "raw" / "spider"
SPLITS_DIR = DATA_DIR / "splits"


def load_data() -> pd.DataFrame:
    """Load train_spider.json and train_others.json as one DataFrame."""
    train_spider = json.load(open(SPIDER_DIR / "train_spider.json"))
    train_others = json.load(open(SPIDER_DIR / "train_others.json"))
    return pd.DataFrame(train_spider + train_others)


def load_schemas() -> dict:
    """Load tables.json as a dictionary indexed by database ID."""
    tables = json.load(open(SPIDER_DIR / "tables.json"))
    return {t["db_id"]: t for t in tables}


def load_split(split: str) -> pd.DataFrame:
    """Return the examples of the "train" or "validation" split."""
    db_ids = json.load(open(SPLITS_DIR / f"{split}.json"))
    df = load_data()
    return df[df["db_id"].isin(db_ids)].reset_index(drop=True)
