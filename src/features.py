
import numpy as np
from scipy import stats
from scipy.ndimage import median_filter
from astropy.timeseries import BoxLeastSquares, LombScargle

from src.config import BIN_DAYS, FLATTEN_WINDOW_DAYS, MIN_PERIOD, MAX_PERIOD

FEATURE_NAMES = [
    "amp", "std", "mad", "skew", "kurt", "frac_below", "frac_above",
    "ls_period", "ls_power", "rise_frac",
    "flat_std_ratio",
    "bls_period", "bls_depth", "bls_duration", "bls_snr",
    "bls_odd_even", "bls_secondary", "bls_depth_vs_amp", "duration_vs_period",
    "ls_bls_period_ratio",
]


def signed_log(x):
    """Periods/depths span many orders of magnitude; a log scale makes them easier
    for Logistic Regression to learn. Lives here (not in train.py) so the saved
    model can be loaded by the app."""
    return np.sign(x) * np.log10(1 + np.abs(x) * 1e3)


# ---------------------------------------------------------------- cleaning
def clean(time, flux):
    """Remove bad points, normalise to 1, bin to 30 minutes."""
    time = np.asarray(time, float)
    flux = np.asarray(flux, float)
    ok = np.isfinite(time) & np.isfinite(flux)
    time, flux = time[ok], flux[ok]
    order = np.argsort(time)
    time, flux = time[order], flux[order] / np.nanmedian(flux[order])

    # remove only UPWARD outliers (cosmic rays, flares). Never clip downward:
    # the dips are exactly what we are looking for!
    med = np.median(flux)
    mad = np.median(np.abs(flux - med)) * 1.4826 + 1e-9
    keep = flux < med + 5 * mad
    time, flux = time[keep], flux[keep]

    # bin to 30 minutes: makes 2-min and FFI data comparable and speeds things up
    edges = np.arange(time.min(), time.max() + BIN_DAYS, BIN_DAYS)
    idx = np.digitize(time, edges)
    counts = np.bincount(idx)
    sums = np.bincount(idx, weights=flux)
    tsum = np.bincount(idx, weights=time)
    good = counts > 0
    return tsum[good] / counts[good], sums[good] / counts[good]


def flatten(time, flux):
    """Remove slow trends with a running median (keeps short dips)."""
    n = max(3, int(FLATTEN_WINDOW_DAYS / BIN_DAYS) | 1)
    trend = median_filter(flux, size=n, mode="nearest")
    return flux / trend, trend


# ---------------------------------------------------------------- features
def _rise_fraction(time, flux, period):
    """Fraction of the cycle spent getting brighter. RR Lyrae rise fast (~0.15),
    eclipses/sine waves are ~0.5."""
    phase = (time / period) % 1
    bins = np.linspace(0, 1, 21)
    idx = np.digitize(phase, bins) - 1
    prof = np.array([np.median(flux[idx == i]) if np.any(idx == i) else np.nan for i in range(20)])
    if np.isnan(prof).all():
        return 0.5
    pmin, pmax = np.nanargmin(prof), np.nanargmax(prof)
    return ((pmax - pmin) % 20) / 20


def extract(time, flux, return_details=False):
    """Clean a light curve and return a dict of features (plus details for plots)."""
    t, f = clean(time, flux)
    if len(t) < 100:
        raise ValueError("Light curve too short after cleaning (need ~2+ days of data).")
    span = t.max() - t.min()
    max_p = min(MAX_PERIOD, span / 2)

    med = np.median(f)
    mad = np.median(np.abs(f - med)) * 1.4826
    feats = {
        "amp": np.percentile(f, 98) - np.percentile(f, 2),
        "std": np.std(f),
        "mad": mad,
        "skew": stats.skew(f),
        "kurt": stats.kurtosis(f),
        "frac_below": np.mean(f < med - 3 * mad),
        "frac_above": np.mean(f > med + 3 * mad),
    }

    # Lomb-Scargle: best period for smooth, repeating variations (pulsations, spots)
    freq = np.linspace(1 / max_p, 1 / 0.05, 5000)
    power = LombScargle(t, f).power(freq)
    best = np.argmax(power)
    ls_period = 1 / freq[best]
    # an eclipsing binary often shows up at half its true period; keep LS as is
    feats["ls_period"] = ls_period
    feats["ls_power"] = power[best]
    feats["rise_frac"] = _rise_fraction(t, f, ls_period)

    # BLS: searches for box-shaped dips (planet transits) in the flattened curve
    ff, trend = flatten(t, f)
    feats["flat_std_ratio"] = np.std(ff) / (np.std(f) + 1e-9)
    periods = np.exp(np.linspace(np.log(MIN_PERIOD), np.log(max_p), 3000))
    durations = [0.04, 0.06, 0.08, 0.12, 0.16, 0.2]
    bls = BoxLeastSquares(t, ff)
    r = bls.power(periods, durations, objective="snr")
    i = np.argmax(r.power)
    P, T0, D, depth = r.period[i], r.transit_time[i], r.duration[i], r.depth[i]
    st = bls.compute_stats(P, D, T0)
    in_tr = bls.transit_mask(t, P, D, T0)
    noise = np.std(ff[~in_tr]) if (~in_tr).sum() > 10 else np.std(ff)
    snr = depth / (noise + 1e-9) * np.sqrt(max(in_tr.sum(), 1))
    d_odd, d_even = st["depth_odd"][0], st["depth_even"][0]
    feats.update({
        "bls_period": P,
        "bls_depth": max(depth, 0),
        "bls_duration": D,
        "bls_snr": snr,
        # planets: odd and even dips are equal. EBs often aren't.
        "bls_odd_even": abs(d_odd - d_even) / (abs(depth) + 1e-9),
        # planets: no dip half-way between transits. EBs: secondary eclipse.
        "bls_secondary": st["depth_phased"][0] / (abs(depth) + 1e-9) if np.isfinite(st["depth_phased"][0]) else 0,
        "bls_depth_vs_amp": depth / (feats["amp"] + 1e-9),
        "duration_vs_period": D / P,
        "ls_bls_period_ratio": ls_period / P,
    })
    feats = {k: float(np.nan_to_num(v)) for k, v in feats.items()}
    if not return_details:
        return feats
    details = {"time": t, "flux": f, "flat": ff, "trend": trend,
               "bls_period": P, "bls_t0": T0, "bls_duration": D, "ls_period": ls_period,
               "in_transit": in_tr}
    return feats, details
