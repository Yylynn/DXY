"""Read the bundled historical engine inputs for this frozen release."""
from pathlib import Path

import pandas as pd


def load_eng5_frame(cutoff):
    path = Path(__file__).resolve().parents[1] / "data" / "eng5_history.parquet"
    return pd.read_parquet(path).loc[:cutoff]
