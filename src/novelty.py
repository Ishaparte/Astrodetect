
import numpy as np
import pandas as pd

from src.config import TARGETS_CSV, FEATURES_CSV

MATCH_ARCSEC = 30   # TESS pixels are 21 arcsec, so stars closer than this count as the same


def find_in_dataset(ticid=None, ra=None, dec=None):
    """Returns None if we can't check, False if the star is new,
    or a dict describing the matching star in our dataset."""
    if not TARGETS_CSV.exists():
        return None
    t = pd.read_csv(TARGETS_CSV)
    used = set(pd.read_csv(FEATURES_CSV).star_id) if FEATURES_CSV.exists() else set(t.star_id)
    t = t[t.star_id.isin(used)]                     # only stars that were really trained/tested on
    if ticid:
        hit = t[t.star_id == f"TIC{int(ticid)}"]
        if len(hit):
            return hit.iloc[0].to_dict()
    if ra is not None and dec is not None and np.isfinite(ra) and np.isfinite(dec):
        r1, d1 = np.radians(t.ra.values.astype(float)), np.radians(t.dec.values.astype(float))
        r0, d0 = np.radians(float(ra)), np.radians(float(dec))
        cos_sep = np.sin(d0) * np.sin(d1) + np.cos(d0) * np.cos(d1) * np.cos(r1 - r0)
        sep_arcsec = np.degrees(np.arccos(np.clip(cos_sep, -1, 1))) * 3600
        i = int(np.nanargmin(sep_arcsec)) if len(sep_arcsec) else None
        if i is not None and sep_arcsec[i] < MATCH_ARCSEC:
            return t.iloc[i].to_dict()
    return False