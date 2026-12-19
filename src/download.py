import argparse
import logging
import os
import shutil
import sys
import tempfile
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from src.config import TARGETS_CSV, LC_DIR

warnings.filterwarnings("ignore")


def log(msg):
    """Print that can't crash: some libraries close or swap sys.stdout in Colab."""
    try:
        sys.__stdout__.write(msg + "\n")
        sys.__stdout__.flush()
    except Exception:
        pass


def fetch(row):
    """Runs in a separate process, so its output can't break the main script."""
    warnings.filterwarnings("ignore")
    logging.getLogger("lightkurve").setLevel(logging.ERROR)   # hide 'quality mask' warnings
    import lightkurve as lk
    from astropy.coordinates import SkyCoord

    out = LC_DIR / f"{row['star_id']}.npz"
    if out.exists():
        return row["star_id"], "cached"
    tmp = tempfile.mkdtemp()
    try:
        # planets are searched by TIC ID, variable stars by sky position
        target = row["target"] if str(row["target"]).startswith("TIC") \
            else SkyCoord(row["ra"], row["dec"], unit="deg")
        # SPOC = 2-minute data; TESS-SPOC = full-frame images. Both are fine because
        # we bin every light curve to 30 minutes later.
        res = lk.search_lightcurve(target, mission="TESS", author=["SPOC", "TESS-SPOC"], radius=10)
        if len(res) == 0:
            return row["star_id"], "no data"
        lc = res[0].download(download_dir=tmp, quality_bitmask="default")
        lc = lc.remove_nans().normalize()
        t = np.asarray(lc.time.value, dtype=float)
        f = np.asarray(lc.flux.value, dtype=float)
        if len(t) < 500:
            return row["star_id"], "too short"
        # write to a temporary name first, then rename: a crash can't leave a half-written file
        part = out.with_name(out.stem + ".part.npz")
        np.savez_compressed(part, time=t, flux=f, sector=int(lc.meta.get("SECTOR", -1)))
        os.replace(part, out)
        return row["star_id"], "ok"
    except Exception as e:  # network hiccups, odd files: skip the star
        return row["star_id"], f"error: {type(e).__name__}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    LC_DIR.mkdir(parents=True, exist_ok=True)
    for p in LC_DIR.glob("*.part.npz"):          # leftovers from an interrupted run
        p.unlink()

    targets = pd.read_csv(TARGETS_CSV)
    if a.limit:
        targets = targets.groupby("stage2").head(a.limit)
    rows = targets.to_dict("records")
    log(f"Checking {len(rows)} stars with {a.workers} parallel workers ...")

    status = {}
    with ProcessPoolExecutor(a.workers) as ex:
        jobs = [ex.submit(fetch, r) for r in rows]
        for i, j in enumerate(as_completed(jobs), 1):
            try:
                sid, s = j.result()
            except Exception as e:                 # a worker died: count it and carry on
                sid, s = f"unknown_{i}", f"error: {type(e).__name__}"
            status[sid] = s
            if i % 25 == 0 or i == len(jobs):
                ok = sum(v in ("ok", "cached") for v in status.values())
                log(f"{i}/{len(jobs)} checked, {ok} light curves saved")

    summary = pd.Series(status).str.split(":").str[0].value_counts()
    log("\n" + summary.to_string())
    saved = {p.stem for p in LC_DIR.glob("*.npz")}
    per_class = targets[targets.star_id.isin(saved)].stage2.value_counts()
    log("\nLight curves per class:\n" + per_class.to_string())