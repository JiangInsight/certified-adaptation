import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("CERTADAPT_DATA", ROOT / "data"))
RESULTS = Path(os.environ.get("CERTADAPT_RESULTS", ROOT / "results"))
PAPER = Path(os.environ.get("CERTADAPT_PAPER", RESULTS / "paper"))
