"""Fetch HaluEval QA data and cache it locally."""
import json
import urllib.request
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_PATH = DATA_DIR / "qa_data.json"
URL = "https://raw.githubusercontent.com/RUCAIBox/HaluEval/main/data/qa_data.json"


def download():
    DATA_DIR.mkdir(exist_ok=True)
    if RAW_PATH.exists():
        print(f"Already cached at {RAW_PATH}")
        return RAW_PATH
    print(f"Downloading HaluEval QA data from {URL} ...")
    with urllib.request.urlopen(URL, timeout=60) as r:
        raw = r.read()
    RAW_PATH.write_bytes(raw)
    print(f"Saved {len(raw) / 1024:.1f} KB to {RAW_PATH}")
    return RAW_PATH


def load_rows():
    path = download()
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


if __name__ == "__main__":
    rows = load_rows()
    print(f"Loaded {len(rows)} QA rows")
    print(rows[0])
