
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src.config import TARGETS_CSV, LC_DIR, FEATURES_CSV
from src.features import extract

warnings.filterwarnings("ignore")


def one(star_id):
    try:
        d = np.load(LC_DIR / f"{star_id}.npz")
        feats = extract(d["time"], d["flux"])
        feats["star_id"] = star_id
        return feats
    except Exception as e:
        print(f"  skipped {star_id}: {e}")
        return None


if __name__ == "__main__":
    targets = pd.read_csv(TARGETS_CSV)
    have = {p.stem for p in LC_DIR.glob("*.npz")}
    targets = targets[targets.star_id.isin(have)]
    print(f"Computing features for {len(targets)} stars ...")
    with ProcessPoolExecutor() as ex:
        rows = [r for r in ex.map(one, targets.star_id, chunksize=8) if r]
    feats = pd.DataFrame(rows)
    df = targets.merge(feats, on="star_id")
    df.to_csv(FEATURES_CSV, index=False)
    print(f"Saved {len(df)} rows to {FEATURES_CSV}")
    print(df.stage2.value_counts())
