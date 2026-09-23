"""Central configuration for the hallucination-detection PoC. Override via CLI flags in run_experiments.py."""
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
EXPERIMENTS_DIR = ROOT / "experiments"
CHECKPOINTS_DIR = ROOT / "checkpoints"
EMBED_CACHE_DIR = DATA_DIR / "embeddings"

NUM_ENCODER_LAYERS = 6  # distilbert-base-uncased: 6 transformer blocks + embedding layer (index 0)


@dataclass
class Config:
    seed: int = 42
    n_rows: int = 2000
    encoder_model: str = "distilbert-base-uncased"
    max_length: int = 96
    hidden_dim: int = 32
    grid_size: int = 5
    spline_order: int = 3
    epochs: int = 60
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    layer: int = 6  # which encoder hidden state to use: 0 = embeddings, 6 = final layer

    def to_dict(self):
        return asdict(self)
