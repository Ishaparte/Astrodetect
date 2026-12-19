import io
import time

import requests
import pandas as pd
from astroquery.vizier import Vizier

from src.config import (DATA, TARGETS_CSV, N_PLANETS, N_PER_VARIABLE_TYPE,
                        MAX_MAG, VSX_TYPES, MIN_PERIOD, MAX_PERIOD)

TAP = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
PLANETS_CACHE = DATA / "planets_raw.csv"
VSX_CACHE = DATA / "vsx_raw.csv"

# VizieR mirrors, closest to India first. The CDS (France) server is only one of them.
VIZIER_MIRRORS = [
    "vizier.iucaa.in",          # Pune, India
    "vizier.cds.unistra.fr",    # Strasbourg, France (main)
    "vizier.cfa.harvard.edu",   # USA
    "vizier.nao.ac.jp",         # Japan
    "vizier.china-vo.org",      # China
    "vizier.inasan.ru",         # Russia
]


# ------------------------------------------------------------------ planets
def get_planets():
    if PLANETS_CACHE.exists():
        df = pd.read_csv(PLANETS_CACHE)
        print(f"TOI table (from cache): {len(df)} rows")
    else:
        query = ("select tid, toi, tfopwg_disp, pl_orbper, pl_trandep, st_tmag, ra, dec "
                 "from toi where tfopwg_disp in ('CP','KP')")
        r = requests.get(TAP, params={"query": query, "format": "csv"}, timeout=180)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        df.to_csv(PLANETS_CACHE, index=False)
        print(f"TOI table: {len(df)} confirmed / known planets")
    df = df[df.pl_orbper.between(MIN_PERIOD + 0.2, MAX_PERIOD) & (df.st_tmag < MAX_MAG)]
    df = df.drop_duplicates("tid").sample(frac=1, random_state=1).head(N_PLANETS)
    return pd.DataFrame({
        "star_id": "TIC" + df.tid.astype(int).astype(str),
        "target": "TIC " + df.tid.astype(int).astype(str),
        "ra": df.ra, "dec": df.dec,
        "stage1": "planet", "stage2": "planet",
        "catalog_period": df.pl_orbper,
    })


# ------------------------------------------------------------------ variables
def _query_vsx(code):
    """Ask each VizieR mirror in turn for one VSX type. Returns a DataFrame."""
    last_err = None
    for server in list(VIZIER_MIRRORS):
        try:
            viz = Vizier(columns=["Name", "Type", "max", "Period", "RAJ2000", "DEJ2000"],
                         column_filters={"Type": f"={code}", "max": f"<{MAX_MAG}",
                                         "Period": f"{MIN_PERIOD}..{MAX_PERIOD}"},
                         row_limit=3000, timeout=30, vizier_server=server)
            res = viz.query_constraints(catalog="B/vsx/vsx")
            df = res[0].to_pandas() if len(res) else pd.DataFrame()
            print(f"    {code}: {len(df)} stars  (via {server})")
            # a mirror that works goes to the front of the list for the next query
            VIZIER_MIRRORS.remove(server); VIZIER_MIRRORS.insert(0, server)
            return df
        except Exception as e:
            last_err = e
            print(f"    {code}: {server} failed ({type(e).__name__}: {str(e)[:80]}), trying next mirror ...")
            time.sleep(1)
    raise RuntimeError(f"All VizieR mirrors failed for type {code}. Last error: {last_err}")


# Gaia DR3 class -> (our label, table with the period, period expression)
GAIA_CLASSES = {
    "eclipsing_binary": ("ECL", "gaiadr3.vari_eclipsing_binary", "1.0 / v.frequency"),
    "rr_lyrae": ("RR", "gaiadr3.vari_rrlyrae", "v.pf"),
    "cepheid": ("CEP", "gaiadr3.vari_cepheid", "v.pf"),
    "rotational": ("SOLAR_LIKE", "gaiadr3.vari_rotation_modulation", "v.best_rotation_period"),
}


def get_variables_gaia():
    """Plan B: Gaia DR3 variable-star classifications from ESA (no VizieR needed)."""
    from astroquery.gaia import Gaia
    parts = []
    for label, (cls, table, period) in GAIA_CLASSES.items():
        q = f"""
        SELECT TOP {N_PER_VARIABLE_TYPE * 3}
               g.source_id, g.ra, g.dec, g.phot_g_mean_mag, {period} AS period
        FROM gaiadr3.vari_classifier_result AS c
        JOIN gaiadr3.gaia_source AS g ON g.source_id = c.source_id
        JOIN {table} AS v ON v.source_id = c.source_id
        WHERE c.best_class_name = '{cls}' AND c.best_class_score > 0.7
          AND g.phot_g_mean_mag < {MAX_MAG}
          AND {period} BETWEEN {MIN_PERIOD} AND {MAX_PERIOD}
        ORDER BY g.random_index
        """
        df = Gaia.launch_job_async(q).get_results().to_pandas()
        df.columns = [c.lower() for c in df.columns]
        print(f"    {cls}: {len(df)} stars  (via Gaia DR3, ESA)")
        parts.append(pd.DataFrame({
            "Name": "Gaia DR3 " + df.source_id.astype(str), "Type": cls,
            "max": df.phot_g_mean_mag, "Period": df.period,
            "RAJ2000": df.ra, "DEJ2000": df.dec, "label": label}))
    return pd.concat(parts, ignore_index=True)


HEASARC_TAP = "https://heasarc.gsfc.nasa.gov/xamin/vo/tap/sync"


def get_variables_heasarc():
    """Plan A: NASA HEASARC's copy of the same AAVSO VSX catalogue (table 'aavsovsx').
    Same labels as VizieR, but served by NASA, which works when CDS is overloaded."""
    from astropy.io.votable import parse_single_table
    parts = []
    for label, codes in VSX_TYPES.items():
        types = ", ".join(f"'{c}'" for c in codes)
        q = (f"SELECT TOP {N_PER_VARIABLE_TYPE * 6} name, variability_type, max_mag, period, ra, dec "
             f"FROM aavsovsx WHERE variability_type IN ({types}) AND variability_flag = 0 "
             f"AND max_mag < {MAX_MAG} AND period BETWEEN {MIN_PERIOD} AND {MAX_PERIOD}")
        r = requests.get(HEASARC_TAP, params={"REQUEST": "doQuery", "LANG": "ADQL",
                                              "FORMAT": "votable", "QUERY": q}, timeout=180)
        r.raise_for_status()
        df = parse_single_table(io.BytesIO(r.content)).to_table().to_pandas()
        df.columns = [c.lower() for c in df.columns]
        print(f"    {label}: {len(df)} stars  (via NASA HEASARC)")
        parts.append(pd.DataFrame({
            "Name": df["name"].astype(str), "Type": df["variability_type"].astype(str),
            "max": df["max_mag"], "Period": df["period"],
            "RAJ2000": df["ra"], "DEJ2000": df["dec"], "label": label}))
    raw = pd.concat(parts, ignore_index=True)
    if raw.label.nunique() < len(VSX_TYPES) or len(raw) == 0:
        raise RuntimeError("HEASARC returned no stars for some classes")
    return raw


def get_variables_vizier():
    parts = []
    for label, codes in VSX_TYPES.items():
        print(f"  {label}")
        for code in codes:
            df = _query_vsx(code)
            if len(df):
                parts.append(df.assign(label=label))
    return pd.concat(parts, ignore_index=True)


def get_variables():
    if VSX_CACHE.exists():
        raw = pd.read_csv(VSX_CACHE)
        print(f"VSX (from cache): {len(raw)} rows")
    else:
        raw = None
        sources = [("NASA HEASARC (VSX copy)", get_variables_heasarc),
                   ("VizieR mirrors", get_variables_vizier),
                   ("Gaia DR3 at ESA", get_variables_gaia)]
        for name, fn in sources:
            print(f"  Trying {name} ...")
            try:
                raw = fn()
                print(f"  -> using {name}")
                break
            except Exception as e:
                print(f"  {name} failed: {type(e).__name__}: {str(e)[:150]}\n")
        if raw is None:
            raise SystemExit("All catalogue sources failed. Try again later or from another network.")
        raw.to_csv(VSX_CACHE, index=False)   # next run won't need the internet for this

    frames = []
    for label, df in raw.groupby("label"):
        df = df.dropna(subset=["Period", "RAJ2000", "DEJ2000"])
        df = df[df.Period.between(MIN_PERIOD, MAX_PERIOD)]
        df = df.sample(frac=1, random_state=1).head(N_PER_VARIABLE_TYPE)
        print(f"  {label}: {len(df)} stars kept")
        frames.append(pd.DataFrame({
            "star_id": "VSX_" + df.Name.astype(str).str.replace(r"[^A-Za-z0-9]+", "_", regex=True),
            "target": df.RAJ2000.round(6).astype(str) + " " + df.DEJ2000.round(6).astype(str),
            "ra": df.RAJ2000, "dec": df.DEJ2000,
            "stage1": "variable", "stage2": label,
            "catalog_period": df.Period,
        }))
    return pd.concat(frames)


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    print("Fetching planets ...")
    planets = get_planets()
    print("Fetching variable stars ...")
    variables = get_variables()
    targets = pd.concat([planets, variables]).drop_duplicates("star_id")
    targets.to_csv(TARGETS_CSV, index=False)
    print(f"\nSaved {len(targets)} targets to {TARGETS_CSV}")
    print(targets.stage2.value_counts())