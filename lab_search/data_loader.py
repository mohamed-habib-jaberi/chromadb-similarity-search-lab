"""Load JSON datasets relative to the project, independent of the working directory."""
import json
from pathlib import Path

# Locate the data folder from this file, regardless of the terminal directory.
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_records(filename):
    return json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
