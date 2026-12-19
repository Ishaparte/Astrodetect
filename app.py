"""AstroDetect web app.   Run:  streamlit run app.py"""
import io
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st

try:
    import plotly.graph_objects as go
except ImportError:
    st.error("Plotly is missing. In the terminal run:  pip install plotly   and then restart the app.")
    st.stop()

from sklearn.model_selection import GroupShuffleSplit

from src.config import (DATA, DEMO, REPORTS, MODELS, LC_DIR, FEATURES_CSV, TARGETS_CSV,
                        CONFIDENCE_THRESHOLD, RANDOM_STATE)
from src.predict import classify, NICE

ROOT = Path(__file__).resolve().parent
ICON = ROOT / "assets" / "saturn.png"
st.set_page_config(page_title="AstroDetect", page_icon=str(ICON) if ICON.exists() else "🪐", layout="wide")

# newer Streamlit renamed use_container_width to width="stretch"
_v = tuple(int(x) for x in st.__version__.split(".")[:2])
FULL = {"width": "stretch"} if _v >= (1, 48) else {"use_container_width": True}

TEAL, PINK, YELLOW, PURPLE, LAV = "#58D5BE", "#FF87BA", "#FFCC46", "#7B61FF", "#A99BFF"
TYPE_NAMES = {"planet": "Planet", "eclipsing_binary": "Eclipsing binary", "rr_lyrae": "RR Lyrae",
              "cepheid": "Cepheid", "rotational": "Rotational"}

# ------------------------------------------------------------------ look
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stText { font-family: Inter, sans-serif; }
[data-testid="stSidebar"] { min-width: 360px !important; max-width: 420px !important; background: #15112E; border-right: 1px solid #2A2452; }
[data-testid="stSidebar"] [data-testid="stSidebarContent"] { padding-top: 1rem; }
.block-container { padding-top: 2rem; max-width: 1400px; }
.ad-brand { display:flex; align-items:center; gap:14px; margin-bottom:8px; }
.ad-name { font-family:'Space Grotesk',sans-serif; font-size:30px; font-weight:700; letter-spacing:-0.5px; line-height:1.1; color:#F7F6FF; }
.ad-tag { font-size:13px; color:#B9B4D6; }
.ad-label { font-size:12px; font-weight:600; color:#B9B4D6; letter-spacing:0.6px; margin:18px 0 6px; }
.ad-card { background:#1B163A; border:1px solid #2A2452; border-radius:16px; padding:18px 22px; height:100%; }
.ad-muted { color:#B9B4D6; font-size:13px; }
.ad-faint { color:#8F89B3; font-size:11px; }
.ad-big { font-family:'Space Grotesk',sans-serif; font-size:34px; font-weight:700; line-height:1.15; }
.ad-pill { display:inline-block; font-size:12px; font-weight:600; padding:4px 10px; border-radius:999px; margin-right:6px; }
.ad-h1 { font-family:'Space Grotesk',sans-serif; font-size:30px; font-weight:700; margin:0 12px 0 0; display:inline-block; vertical-align:middle; }
.ad-h2 { font-size:18px; font-weight:600; margin:6px 0 2px; }
.ad-grid { display:grid; gap:12px; }
.ad-tile { background:#1B163A; border:1px solid #2A2452; border-radius:14px; padding:14px 16px; }
.ad-tile .v { font-size:24px; font-weight:600; margin-top:4px; }
.ad-clue { display:flex; gap:14px; align-items:flex-start; background:#1B163A; border:1px solid #2A2452; border-radius:14px; padding:14px 16px; }
.ad-ico { flex:none; width:28px; height:28px; border-radius:50%; display:flex; align-items:center; justify-content:center; font-weight:700; font-size:13px; }
.ad-cm { display:grid; gap:4px; }
.ad-cm div { height:40px; border-radius:8px; display:flex; align-items:center; justify-content:center; font-weight:600; }
</style>
""", unsafe_allow_html=True)


def pill(text, bg, fg):
    return f"<span class='ad-pill' style='background:{bg};color:{fg}'>{text}</span>"


GOOD = ("#0F3A33", "#8FF0D9")
BAD = ("#4A1830", "#FFB3CF")
WARN = ("#4A3A10", "#FFDB7A")

if not (MODELS / "stage1.joblib").exists():
    st.error("No trained model found. Run `python -m src.train` first.")
    st.stop()


# ------------------------------------------------------------------ data helpers
@st.cache_resource
def load_models():
    return joblib.load(MODELS / "stage1.joblib"), joblib.load(MODELS / "stage2.joblib")


@st.cache_data
def load_metrics():
    p = REPORTS / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_data
def test_set():
    """Rebuild the exact test split train.py used (same random seed) and score every test star."""
    if not FEATURES_CSV.exists():
        return None, None, None
    df = pd.read_csv(FEATURES_CSV)
    s1, s2 = load_models()
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    _, te = next(split.split(df, groups=df.star_id))
    t = df.iloc[te].copy()
    t["pred1"] = s1["encoder"].inverse_transform(s1["model"].predict(t[s1["features"]].values))
    t["right"] = t.pred1 == t.stage1
    # stage 2 test split (on variable stars only), for its confusion matrix
    v = df[df.stage1 == "variable"]
    _, te2 = next(split.split(v, groups=v.star_id))
    v = v.iloc[te2].copy()
    v["pred2"] = s2["encoder"].inverse_transform(s2["model"].predict(v[s2["features"]].values))
    demo_ids = set(pd.read_csv(DEMO / "demo_stars.csv").star_id) if (DEMO / "demo_stars.csv").exists() else set()
    t["demo"] = t.star_id.isin(demo_ids)
    return t, v, list(s2["encoder"].classes_)


def load_npz(star_id):
    for folder in (LC_DIR, DEMO):
        f = folder / f"{star_id}.npz"
        if f.exists():
            d = np.load(f)
            return d["time"], d["flux"]
    raise FileNotFoundError(f"No light curve file for {star_id} in data\\lc or demo")


SEARCH_TIMEOUT = 60      # seconds to wait for NASA MAST before giving up
PIPELINES = ["SPOC", "TESS-SPOC", "QLP"]   # best first


class StarNotFound(Exception):
    """Raised with a friendly, ready-to-show message."""


def _query(target):
    """A TIC ID or name stays text; two numbers become a sky position (RA Dec in degrees)."""
    parts = target.replace(",", " ").split()
    if len(parts) == 2 and all(x.replace(".", "", 1).lstrip("+-").isdigit() for x in parts):
        from astropy.coordinates import SkyCoord
        return SkyCoord(float(parts[0]), float(parts[1]), unit="deg")
    return target


def _with_timeout(fn, *args):
    from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutTimeout
    ex = ThreadPoolExecutor(max_workers=1)
    fut = ex.submit(fn, *args)
    try:
        return fut.result(timeout=SEARCH_TIMEOUT)
    except FutTimeout:
        raise StarNotFound(f"NASA MAST did not answer within {SEARCH_TIMEOUT} seconds. "
                           "It may be busy, or your internet is slow. Please try again in a minute.")
    finally:
        ex.shutdown(wait=False)


@st.cache_resource(show_spinner=False, ttl=3600)
def tess_search(target):
    """ONE search across all three pipelines. Returns the search result (may be empty)."""
    import lightkurve as lk
    try:
        return lk.search_lightcurve(_query(target), radius=10, mission="TESS", author=PIPELINES)
    except Exception as e:
        msg = str(e)
        if "resolve" in msg.lower() or "not found" in msg.lower():
            raise StarNotFound(f"The name '{target}' was not recognised. Check the spelling, "
                               "or use its TIC ID (e.g. TIC 100100827) or RA Dec in degrees.")
        raise StarNotFound(f"NASA MAST search failed ({type(e).__name__}). Check your internet and try again.")


@st.cache_data(show_spinner=False, ttl=3600)
def tess_download(target, idx):
    res = tess_search(target)
    lc = res[idx].download(quality_bitmask="default").remove_nans().normalize()
    m = lc.meta
    author = str(res.author[idx])
    source = str(res.mission[idx]) + ("" if author in ("SPOC", "TESS-SPOC") else f", {author} pipeline")
    return (np.asarray(lc.time.value, float), np.asarray(lc.flux.value, float), source,
            m.get("TICID"), m.get("RA_OBJ"), m.get("DEC_OBJ"))


# ------------------------------------------------------------------ catalogue checks (all in this file)
NASA_TAP = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
HEASARC_TAP = "https://heasarc.gsfc.nasa.gov/xamin/vo/tap/sync"
RADIUS_ARCSEC = 30

TOI_DISP = {"CP": ("planet", "Planet (confirmed)"), "KP": ("planet", "Planet (known)"),
            "PC": ("planet", "Planet candidate (not yet confirmed)"),
            "APC": ("planet", "Planet candidate (ambiguous)"),
            "FP": ("variable", "Not a planet (false positive)"), "FA": ("variable", "Not a planet (false alarm)")}


def vsx_to_type(code):
    """Turn a VSX variability code like 'RRAB/BL' or 'EA' into our class names."""
    c = str(code).upper().split("/")[0].strip(" :")
    if c.startswith(("EA", "EB", "EW", "E")) and not c.startswith("ELL"):
        return "eclipsing_binary", "Eclipsing binary"
    if c.startswith("RR"):
        return "rr_lyrae", "RR Lyrae"
    if c.startswith(("DCEP", "CEP", "CW", "ACEP", "BLBOO")):
        return "cepheid", "Cepheid"
    if c.startswith(("ROT", "BY", "RS", "FKCOM", "SXARI")):
        return "rotational", "Rotational (spotted) star"
    return "variable", f"Other variable star ({code})"


def _sep_arcsec(ra0, dec0, ra, dec):
    r0, d0, r1, d1 = map(np.radians, (ra0, dec0, np.asarray(ra, float), np.asarray(dec, float)))
    c = np.sin(d0) * np.sin(d1) + np.cos(d0) * np.cos(d1) * np.cos(r1 - r0)
    return np.degrees(np.arccos(np.clip(c, -1, 1))) * 3600


def _tap(url, query, fmt="csv"):
    if url == NASA_TAP:   # the Exoplanet Archive uses its own short form
        params = {"query": query, "format": fmt}
    else:
        params = {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": fmt, "QUERY": query}
    r = requests.get(url, params=params, timeout=20)
    r.raise_for_status()
    return r


def _local(ticid, ra, dec):
    p = DATA / "planets_raw.csv"
    if ticid and p.exists():
        t = pd.read_csv(p)
        hit = t[t.tid.astype("int64") == int(ticid)]
        if len(hit):
            typ, text = TOI_DISP.get(str(hit.iloc[0].tfopwg_disp), ("planet", "Planet"))
            return {"type": typ, "text": f"{text}, orbit {hit.iloc[0].pl_orbper:.2f} days", "source": "NASA TOI list (saved copy)"}
    v = DATA / "vsx_raw.csv"
    if ra is not None and v.exists():
        t = pd.read_csv(v).dropna(subset=["RAJ2000", "DEJ2000"])
        if len(t):
            sep = _sep_arcsec(ra, dec, t.RAJ2000, t.DEJ2000)
            i = int(np.argmin(sep))
            if sep[i] < RADIUS_ARCSEC:
                typ, text = vsx_to_type(t.iloc[i].Type)
                return {"type": typ, "text": f"{text} · {t.iloc[i].Name}", "source": "VSX list (saved copy)"}
    return None


def _nasa(ticid):
    if not ticid:
        return None
    r = _tap(NASA_TAP, f"select toi, tfopwg_disp, pl_orbper from toi where tid = {int(ticid)}")
    t = pd.read_csv(io.StringIO(r.text))
    if len(t):
        disp = [str(d) for d in t.tfopwg_disp]
        best = next((d for d in ("CP", "KP", "PC", "APC", "FP", "FA") if d in disp), None)
        if best:
            typ, text = TOI_DISP[best]
            row = t[t.tfopwg_disp == best].iloc[0]
            return {"type": typ, "text": f"{text} · TOI-{row.toi}", "source": "NASA Exoplanet Archive"}
    r = _tap(NASA_TAP, f"select pl_name, pl_orbper from pscomppars where tic_id = 'TIC {int(ticid)}'")
    t = pd.read_csv(io.StringIO(r.text))
    if len(t):
        return {"type": "planet", "text": f"Planet (confirmed) · {t.iloc[0].pl_name}", "source": "NASA Exoplanet Archive"}
    return None


def _vsx_online(ra, dec):
    if ra is None:
        return None
    from astropy.io.votable import parse_single_table
    q = (f"SELECT TOP 5 name, variability_type, ra, dec FROM aavsovsx WHERE "
         f"CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {float(ra)}, {float(dec)}, {RADIUS_ARCSEC / 3600})) = 1")
    r = _tap(HEASARC_TAP, q, fmt="votable")
    t = parse_single_table(io.BytesIO(r.content)).to_table().to_pandas()
    if not len(t):
        return None
    t.columns = [c.lower() for c in t.columns]
    t = t.assign(sep=_sep_arcsec(ra, dec, t["ra"], t["dec"])).sort_values("sep")
    typ, text = vsx_to_type(t.iloc[0].variability_type)
    return {"type": typ, "text": f"{text} · {t.iloc[0]['name']}", "source": "VSX variable-star catalogue (NASA HEASARC)"}


def lookup(ticid=None, ra=None, dec=None):
    """Returns {'type', 'text', 'source'} or {'type': None, ...} if nothing is found."""
    errors = []
    for fn, args in ((_local, (ticid, ra, dec)), (_nasa, (ticid,)), (_vsx_online, (ra, dec))):
        try:
            hit = fn(*args)
            if hit:
                return hit
        except Exception as e:  # offline or a server is busy: try the next source
            errors.append(type(e).__name__)
    if errors:
        return {"type": None, "text": "Could not reach the online catalogues", "source": "check your internet"}
    return {"type": None, "text": "Not found in NASA's planet lists or the VSX variable-star catalogue", "source": ""}


def find_in_dataset(ticid=None, ra=None, dec=None):
    """Was this star in our training or test data? None = can't check, False = new star,
    else a dict describing the matching star."""
    if not TARGETS_CSV.exists():
        return None
    t = pd.read_csv(TARGETS_CSV)
    used = set(pd.read_csv(FEATURES_CSV).star_id) if FEATURES_CSV.exists() else set(t.star_id)
    t = t[t.star_id.isin(used)]
    if ticid:
        hit = t[t.star_id == f"TIC{int(ticid)}"]
        if len(hit):
            return hit.iloc[0].to_dict()
    if ra is not None and dec is not None and np.isfinite(ra) and np.isfinite(dec) and len(t):
        sep = _sep_arcsec(float(ra), float(dec), t.ra, t.dec)
        i = int(np.nanargmin(sep))
        if sep[i] < RADIUS_ARCSEC:
            return t.iloc[i].to_dict()
    return False


@st.cache_data(show_spinner=False)
def catalog_answer(ticid, ra, dec):
    return lookup(ticid, ra, dec)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    logo = (f"<img src='data:image/png;base64,{__import__('base64').b64encode(ICON.read_bytes()).decode()}' width='48'>"
            if ICON.exists() else
            "<svg width='48' height='48' viewBox='0 0 48 48'><circle cx='24' cy='24' r='12' fill='#7B61FF'/>"
            "<ellipse cx='24' cy='24' rx='21' ry='7' fill='none' stroke='#FFCC46' stroke-width='2.5' transform='rotate(-20 24 24)'/></svg>")
    st.markdown(f"<div class='ad-brand'>{logo}<div><div class='ad-name'>AstroDetect</div>"
                f"<div class='ad-tag'>Planet or variable star?</div></div></div>", unsafe_allow_html=True)

    st.markdown("<div class='ad-label'>CHOOSE A STAR</div>", unsafe_allow_html=True)
    modes = ["Demo", "Test set", "Search", "Upload"]
    mode = (st.segmented_control("Mode", modes, default="Demo", label_visibility="collapsed")
            if hasattr(st, "segmented_control") else st.radio("Mode", modes, horizontal=True, label_visibility="collapsed")) or "Demo"

    time_arr = flux_arr = None
    star_name, catalog, novelty, badge = None, None, None, None
    tst, var_test, s2_classes = test_set()

    if mode == "Demo":
        demo_csv = DEMO / "demo_stars.csv"
        if not demo_csv.exists():
            st.warning("demo\\demo_stars.csv not found. Run python -m src.train first.")
        else:
            demo = pd.read_csv(demo_csv)
            labels = [f"{r_.star_id}  (true: {TYPE_NAMES.get(r_.stage2, r_.stage2)})" for r_ in demo.itertuples()]
            pick = st.selectbox("Star", range(len(demo)), format_func=lambda i: labels[i])
            st.caption("These stars were NOT used for training.")
            try:
                time_arr, flux_arr = load_npz(demo.star_id[pick])
                star_name = demo.star_id[pick]
                t2 = demo.stage2[pick]
                catalog = {"type": t2, "text": TYPE_NAMES.get(t2, t2), "source": "the catalogue we trained with"}
                badge = pill("Demo star · never used in training", *GOOD)
            except FileNotFoundError as e:
                st.error(str(e))

    elif mode == "Test set":
        if tst is None:
            st.warning("data\\features.csv not found, so the test set can't be listed.")
        else:
            st.caption(f"The {len(tst)} stars the model never saw while learning")
            q = st.text_input("Search by ID", placeholder="TIC 13533330", label_visibility="collapsed")
            c1, c2 = st.columns(2)
            ftype = c1.selectbox("Type", ["All types"] + list(TYPE_NAMES.values()))
            fres = c2.selectbox("Result", ["All", "Right", "Wrong", "Demo picks"])
            view = tst
            if q:
                view = view[view.star_id.str.replace(" ", "").str.contains(q.replace(" ", ""), case=False)]
            if ftype != "All types":
                view = view[view.stage2.map(TYPE_NAMES) == ftype]
            if fres == "Right":
                view = view[view.right]
            elif fres == "Wrong":
                view = view[~view.right]
            elif fres == "Demo picks":
                view = view[view.demo]
            view = view.sort_values(["demo", "right"], ascending=[False, True])
            st.markdown(f"<div class='ad-muted'>Showing <b>{len(view)}</b> of {len(tst)} · "
                        f"{int(tst.right.sum())} right overall (planet vs variable)</div>", unsafe_allow_html=True)
            if len(view):
                ids = list(view.star_id)
                info = view.set_index("star_id")
                pick = st.selectbox("Star", ids, label_visibility="collapsed", format_func=lambda s: (
                    ("⭐ " if info.loc[s, "demo"] else "") + ("✓ " if info.loc[s, "right"] else "✗ ")
                    + s + " · " + TYPE_NAMES.get(info.loc[s, "stage2"], info.loc[s, "stage2"])))
                try:
                    time_arr, flux_arr = load_npz(pick)
                    star_name = pick
                    t2 = info.loc[pick, "stage2"]
                    catalog = {"type": t2, "text": TYPE_NAMES.get(t2, t2), "source": "the catalogue we trained with"}
                    badge = pill("Test set · never used in training", *GOOD)
                except FileNotFoundError as e:
                    st.error(str(e))
            else:
                st.info("No stars match these filters.")

    elif mode == "Search":
        target = st.text_input("TIC ID, star name, or RA Dec in degrees", "WASP-18")
        st.caption("Try: WASP-18 · LHS 3844 · WASP-4  (some stars have no TESS light curve)")
        if st.button("Download and classify", type="primary", **FULL):
            st.session_state.pop("star", None)
            target = target.strip()
            if not target:
                st.error("Type a star name, TIC ID, or RA Dec first.")
            else:
                with st.status(f"Looking for {target} ...", expanded=True) as box:
                    try:
                        box.write("1 of 3 · Finding the star and checking which TESS data exists")
                        res = _with_timeout(tess_search, target)
                        if len(res) == 0:
                            raise StarNotFound(
                                f"TESS has no ready-made light curve for {target}. This happens when TESS "
                                "never looked at that part of the sky, or the star is too bright or too faint "
                                "for NASA's pipelines. Try another star, or its TIC ID.")
                        authors = [str(a) for a in res.author]
                        idx = next(i for p in PIPELINES for i, a in enumerate(authors) if a == p)
                        box.write(f"2 of 3 · Found {len(res)} light curve(s). Downloading {res.mission[idx]} ({authors[idx]})")
                        data = _with_timeout(tess_download, target, idx)
                        box.write("3 of 3 · Done")
                        st.session_state["star"] = (target, *data)
                        box.update(label=f"Loaded {target}", state="complete", expanded=False)
                    except StarNotFound as e:
                        box.update(label=f"Could not load {target}", state="error", expanded=True)
                        st.error(str(e))
                    except Exception as e:
                        box.update(label=f"Could not load {target}", state="error", expanded=True)
                        st.error(f"Download failed ({type(e).__name__}: {e}). Try again, or try another star.")
        if "star" in st.session_state and len(st.session_state["star"]) == 7:
            name, time_arr, flux_arr, source, ticid, ra, dec = st.session_state["star"]
            star_name = name + (f" (TIC {ticid})" if ticid else "")
            st.success(f"Showing {name} ({source}" + (f", TIC {ticid})" if ticid else ")"))
            novelty = find_in_dataset(ticid, ra, dec)
            if novelty:   # in our dataset: we already know the catalogue answer
                t2 = novelty["stage2"]
                catalog = {"type": t2, "text": TYPE_NAMES.get(t2, t2), "source": "the catalogue we trained with"}
            else:         # new star: look it up in the saved NASA lists, then online
                with st.spinner("Checking NASA and VSX catalogues ..."):
                    catalog = catalog_answer(ticid, ra, dec)
            if novelty:
                badge = pill(f"In our dataset as {novelty['star_id']}: not a fresh test", *WARN)
            elif novelty is False:
                badge = pill("New star: never in our training or test data", *GOOD)
            badge = (badge or "") + pill(source, "#231D48", "#CFC6FF")

    else:
        up = st.file_uploader("CSV with columns: time (days) and flux", type="csv")
        if up:
            df_up = pd.read_csv(up)
            df_up.columns = [c.lower().strip() for c in df_up.columns]
            if {"time", "flux"} <= set(df_up.columns):
                time_arr, flux_arr, star_name = df_up["time"].values, df_up["flux"].values, up.name
                badge = pill("Uploaded file", "#231D48", "#CFC6FF")
            else:
                st.error("The CSV needs a 'time' column (days) and a 'flux' column.")

    m = load_metrics()
    if m:
        st.markdown(f"""<div class='ad-card' style='margin-top:24px;padding:14px 16px'>
        <div class='ad-label' style='margin-top:0'>MODEL ON UNSEEN STARS</div>
        <div class='ad-grid' style='grid-template-columns:repeat(3,1fr)'>
        <div><div style='font-size:22px;font-weight:600;color:{TEAL}'>{m['stage1']['test_accuracy']:.0%}</div><div class='ad-faint'>planet vs variable<br>F1 {m['stage1']['test_macro_f1']:.2f}</div></div>
        <div><div style='font-size:22px;font-weight:600;color:{PINK}'>{m['stage2']['test_accuracy']:.0%}</div><div class='ad-faint'>variable type<br>F1 {m['stage2']['test_macro_f1']:.2f}</div></div>
        <div><div style='font-size:22px;font-weight:600;color:{YELLOW}'>{m['model_size_kb'] / 1024:.1f} MB</div><div class='ad-faint'>model size</div></div>
        </div></div>""", unsafe_allow_html=True)

# ------------------------------------------------------------------ main
if time_arr is None:
    st.markdown("<div class='ad-h1'>Pick a star on the left to start</div>", unsafe_allow_html=True)
    st.caption("Pick a demo star, browse the whole test set, search any TESS star, or upload your own light curve.")
    st.stop()

t0 = time.perf_counter()
try:
    r = classify(time_arr, flux_arr)
except Exception as e:
    st.error(f"Could not analyse this star: {type(e).__name__}: {e}")
    with st.expander("Technical details (send these if you need help)"):
        st.exception(e)
    st.stop()
elapsed = time.perf_counter() - t0
det, f = r["details"], r["features"]
is_planet = r["label"] == NICE["planet"]
uses_dips = is_planet or r["label"] == NICE["eclipsing_binary"]
colour = YELLOW if not r["sure"] else (TEAL if is_planet else PINK)

st.markdown(f"<div style='margin-bottom:14px'><span class='ad-h1'>{star_name}</span>"
            f"{pill('TESS · 30-min bins', '#231D48', '#CFC6FF')}{badge or ''}</div>", unsafe_allow_html=True)

# answer + confidence
truth_html = ""
if catalog:
    pred_type = "planet" if is_planet else next((k for k, v in NICE.items() if v == r["label"]), "variable")
    ct = catalog["type"]
    if ct is None:
        verdict = pill("no catalogue answer", "#231D48", "#CFC6FF")
    elif not r["sure"]:
        verdict = pill("model not sure", *WARN)
    else:
        ok = pred_type == ct or (ct == "variable" and pred_type != "planet")
        verdict = pill("✓ match" if ok else "✗ mismatch", *(GOOD if ok else BAD))
    src_txt = f"<div class='ad-faint' style='margin-top:4px'>Source: {catalog['source']}</div>" if catalog.get("source") else ""
    truth_html = (f"<div style='margin-top:12px;font-size:14px'><span class='ad-muted'>Catalogue says:</span> "
                  f"<b>{catalog['text']}</b> &nbsp;{verdict}</div>{src_txt}")
a, b = st.columns([2, 1])
a.markdown(f"<div class='ad-card'><div class='ad-muted'>Our answer</div>"
           f"<div class='ad-big' style='color:{colour}'>{r['label']}</div>{truth_html}</div>", unsafe_allow_html=True)
conf = r["confidence"]
b.markdown(f"""<div class='ad-card'><div style='display:flex;justify-content:space-between'>
<span class='ad-muted'>Confidence</span><span class='ad-muted'>analysed in {elapsed:.1f} s</span></div>
<div style='font-size:34px;font-weight:600'>{conf:.0%}</div>
<div style='position:relative;height:10px;border-radius:6px;background:#2A2452;margin-top:10px'>
<div style='height:10px;border-radius:6px;width:{conf * 100:.0f}%;background:{colour}'></div>
<div style='position:absolute;left:{CONFIDENCE_THRESHOLD * 100:.0f}%;top:-4px;width:2px;height:18px;background:#F7F6FF'></div></div>
<div class='ad-faint' style='margin-top:8px'>Below the {CONFIDENCE_THRESHOLD:.0%} line the app says "Not sure"</div></div>""",
           unsafe_allow_html=True)
if novelty is False:
    st.success("New star: it was NOT in our training or test data, so this is a fresh test of the model.")
elif novelty:
    st.warning(f"This star IS in our dataset (as {novelty['star_id']}), so it is not a fresh test. "
               "Try another star for a fair check.")
if not r["sure"]:
    st.warning(f"The model is less than {CONFIDENCE_THRESHOLD:.0%} confident, so this star should be checked by a person.")


def style_fig(fig, h):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#B9B4D6", family="Inter"),
                      legend=dict(orientation="h", y=1.08, x=1, xanchor="right"), hovermode="closest")
    fig.update_xaxes(gridcolor="#2A2452", zeroline=False)
    fig.update_yaxes(gridcolor="#2A2452", zeroline=False)
    return fig


# light curve
st.markdown("<div class='ad-h2'>Light curve</div><div class='ad-muted'>Hover for values · drag to zoom · double-click to reset</div>",
            unsafe_allow_html=True)
fig = go.Figure(go.Scattergl(x=det["time"], y=det["flux"], mode="markers", name="brightness",
                             marker=dict(size=3, color="#9AA0FF"),
                             hovertemplate="day %{x:.2f}<br>brightness %{y:.4f}<extra></extra>"))
if uses_dips and det["in_transit"].any():
    mk = det["in_transit"]
    fig.add_trace(go.Scattergl(x=det["time"][mk], y=det["flux"][mk], mode="markers", name="dips the model used",
                               marker=dict(size=4, color=YELLOW), hovertemplate="day %{x:.2f}<br>%{y:.4f}<extra></extra>"))
fig.update_xaxes(title="Time (days)")
fig.update_yaxes(title="Brightness")
st.plotly_chart(style_fig(fig, 300), **FULL)

# folded + probabilities
P = det["bls_period"] if uses_dips else det["ls_period"]
left, right = st.columns([1.15, 1])
with left:
    st.markdown(f"<div class='ad-h2'>Folded at {P:.3f} days</div><div class='ad-muted'>Every cycle stacked on top of each other</div>",
                unsafe_allow_html=True)
    y = det["flat"] if uses_dips else det["flux"]
    phase = ((det["time"] - (det["bls_t0"] if uses_dips else det["time"][0])) / P + 0.25) % 1 - 0.25
    fig = go.Figure(go.Scattergl(x=phase, y=y, mode="markers", marker=dict(size=3, color=colour, opacity=0.6),
                                 hovertemplate="phase %{x:.3f}<br>%{y:.4f}<extra></extra>"))
    fig.update_xaxes(title="Phase (one cycle)")
    st.plotly_chart(style_fig(fig, 280), **FULL)
with right:
    st.markdown("<div class='ad-h2'>Model probabilities</div><div class='ad-muted'>Share of the model's votes for each answer</div>",
                unsafe_allow_html=True)
    probs = dict(r["stage1_probs"])
    if r["stage2_probs"]:
        var = probs.pop("variable")
        probs.update({k: var * v for k, v in r["stage2_probs"].items()})
    s = pd.Series(probs).rename(lambda k: NICE.get(k, k)).sort_values()
    cols = [TEAL if k == NICE["planet"] else (LAV if k == "variable" else PINK) for k in s.index]
    fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h", marker_color=cols,
                           text=[f"{v:.0%}" for v in s.values], textposition="outside",
                           hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
    fig.update_xaxes(range=[0, 1.12], tickformat=".0%")
    st.plotly_chart(style_fig(fig, 280), **FULL)

# why this answer
planet_side = ("Points to a planet", *GOOD)
var_side = ("Points to a variable star", *BAD)
amp = f["amp"] * 100
clues = [
    ("How big is the change?", f"About {amp:.1f}% from faintest to brightest",
     planet_side if amp < 3 else var_side),
    ("Dips or waves?", "Mostly smooth waves from the star itself" if f["flat_std_ratio"] < 0.5 else "Flat light with short dips",
     var_side if f["flat_std_ratio"] < 0.5 else planet_side),
    ("Same depth every time?", "Odd and even dips match" if f["bls_odd_even"] < 0.3 else "Odd and even dips differ, like two stars",
     planet_side if f["bls_odd_even"] < 0.3 else var_side),
    ("A dip halfway between?", "Yes, a sign of a second star" if f["bls_secondary"] > 0.2 else "No dip halfway",
     var_side if f["bls_secondary"] > 0.2 else planet_side),
]
n_planet = sum(c[2] is planet_side for c in clues)
cards = "".join(
    f"<div class='ad-clue'><span class='ad-ico' style='background:{side[1]};color:{side[2]}'>{'✓' if side is planet_side else '!'}</span>"
    f"<div style='flex:1'><div style='font-size:15px;font-weight:600'>{q}</div><div class='ad-muted'>{a_}</div></div>"
    f"{pill(side[0], side[1], side[2])}</div>" for q, a_, side in clues)
st.markdown(f"<div class='ad-h2' style='margin-top:10px'>Why this answer?</div>"
            f"<div class='ad-muted' style='margin-bottom:8px'>The four questions an astronomer would ask, answered from this star's measurements</div>"
            f"<div class='ad-grid' style='grid-template-columns:repeat(auto-fit,minmax(380px,1fr))'>{cards}</div>"
            f"<div class='ad-tile' style='margin-top:10px;background:#231D48'>{n_planet} of 4 clues point to a planet, "
            f"{4 - n_planet} to a variable star. The model weighs all {len(load_models()[0]['features'])} measurements, not just these four.</div>",
            unsafe_allow_html=True)

# measured
tiles = [("Period", f"{P:.3f} d", "how often it repeats"), ("Dip depth", f"{f['bls_depth'] * 100:.2f}%", "planets: usually under 2%"),
         ("Odd/even difference", f"{f['bls_odd_even']:.2f}", "planets: close to 0"),
         ("Brightness range", f"{amp:.2f}%", "size of the whole change")]
st.markdown("<div class='ad-h2' style='margin-top:18px'>What the model measured</div>"
            "<div class='ad-grid' style='grid-template-columns:repeat(auto-fit,minmax(180px,1fr))'>"
            + "".join(f"<div class='ad-tile'><div class='ad-muted'>{l}</div><div class='v'>{v}</div><div class='ad-faint'>{h}</div></div>"
                      for l, v, h in tiles) + "</div>", unsafe_allow_html=True)

# model performance
if m:
    p1 = m["stage1"]["per_class"].get("planet", {})
    perf = [("Stage 1 macro-F1", f"{m['stage1']['test_macro_f1']:.2f}", "planet vs variable", TEAL),
            ("Stage 1 accuracy", f"{m['stage1']['test_accuracy']:.0%}", f"{m['stage1']['n_test_stars']} test stars", TEAL),
            ("Planet precision", f"{p1.get('precision', 0):.0%}", "a planet answer is right", TEAL),
            ("Planet recall", f"{p1.get('recall', 0):.0%}", "real planets found", TEAL),
            ("Stage 2 macro-F1", f"{m['stage2']['test_macro_f1']:.2f}", "variable type", PINK),
            ("Stage 2 accuracy", f"{m['stage2']['test_accuracy']:.0%}", f"{m['stage2']['n_test_stars']} test stars", PINK),
            ("Model size", f"{m['model_size_kb'] / 1024:.1f} MB", "runs on a laptop", YELLOW)]

    def cm_html(title, labels, mat):
        mx = max(max(row) for row in mat) or 1
        cols = f"grid-template-columns:110px repeat({len(labels)},1fr)"
        head = f"<div class='ad-cm' style='{cols}'><span></span>" + "".join(
            f"<span class='ad-faint' style='text-align:center'>{l}</span>" for l in labels) + "</div>"
        rows = ""
        for i, row in enumerate(mat):
            cells = ""
            for j, v in enumerate(row):
                if i == j:
                    bg, fg = f"rgba(123,97,255,{0.35 + 0.65 * v / mx:.2f})", "#FFFFFF"
                elif v:
                    bg, fg = f"rgba(255,135,186,{min(0.68, 0.18 + 0.04 * v):.2f})", "#FFD6E6"
                else:
                    bg, fg = "#231D48", "#8F89B3"
                cells += f"<div style='background:{bg};color:{fg}'>{v}</div>"
            rows += f"<div class='ad-cm' style='{cols};margin-top:4px'><span class='ad-muted' style='align-self:center'>{labels[i]}</span>{cells}</div>"
        return (f"<div class='ad-tile'><div style='font-size:15px;font-weight:600'>{title}</div>"
                f"<div class='ad-faint' style='margin:2px 0 10px'>Rows: true type · Columns: model's answer · Diagonal = correct</div>{head}{rows}</div>")

    st.markdown("<div class='ad-h2' style='margin-top:24px;font-family:Space Grotesk,sans-serif;font-size:22px'>How good is the model?</div>"
                "<div class='ad-muted' style='margin-bottom:10px'>Scored on test stars it never saw while learning</div>"
                "<div class='ad-grid' style='grid-template-columns:repeat(auto-fit,minmax(200px,1fr))'>"
                + "".join(f"<div class='ad-tile'><div class='ad-muted'>{l}</div><div class='v' style='color:{c}'>{v}</div>"
                          f"<div class='ad-faint'>{h}</div></div>" for l, v, h, c in perf) + "</div>", unsafe_allow_html=True)
    if tst is not None:
        lab1 = ["planet", "variable"]
        mat1 = [[int(((tst.stage1 == a_) & (tst.pred1 == b_)).sum()) for b_ in lab1] for a_ in lab1]
        mat2 = [[int(((var_test.stage2 == a_) & (var_test.pred2 == b_)).sum()) for b_ in s2_classes] for a_ in s2_classes]
        c1, c2 = st.columns(2)
        c1.markdown(cm_html("Stage 1: planet vs variable", ["Planet", "Variable"], mat1), unsafe_allow_html=True)
        c2.markdown(cm_html("Stage 2: variable type", [TYPE_NAMES.get(c, c) for c in s2_classes], mat2), unsafe_allow_html=True)
    else:   # no features.csv: fall back to the confusion-matrix pictures made by train.py
        imgs = sorted(REPORTS.glob("*confusion.png"))
        if imgs:
            for col, im in zip(st.columns(len(imgs)), imgs):
                col.image(str(im))