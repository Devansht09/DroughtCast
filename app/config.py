import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.getenv("DC_DATA", ROOT / "data"))
MODELS = Path(os.getenv("DC_MODELS", ROOT / "models"))
FIRST_TEST = int(os.getenv("DC_FIRST_TEST", "0")) or None  # first rolling test year; 0 = automatic (last ~10 years)
