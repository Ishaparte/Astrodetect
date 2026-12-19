
import numpy as np
import pandas as pd
from src.config import LC_DIR, TARGETS_CSV

rng = np.random.default_rng(0)


def base_time():
    t = np.arange(0, 27, 2 / 60 / 24)                # 27 days at 2-min cadence
    return t[(t < 13) | (t > 14.2)]                  # mid-sector data gap like TESS


def transit(t, P, t0, depth, dur, v_shape=False):
    ph = ((t - t0 + P / 2) % P) - P / 2
    x = np.abs(ph) / (dur / 2)
    if v_shape:
        return np.where(x < 1, depth * (1 - x), 0)
    return np.where(x < 0.8, depth, np.where(x < 1, depth * (1 - x) / 0.2, 0))


def make(kind):
    t = base_time()
    noise = rng.uniform(3e-4, 2e-3)
    f = 1 + rng.normal(0, noise, t.size) + 0.002 * np.sin(2 * np.pi * t / rng.uniform(8, 30))
    if kind == "planet":
        P = rng.uniform(0.8, 12); f -= transit(t, P, rng.uniform(0, P), rng.uniform(0.002, 0.02), rng.uniform(0.06, 0.18))
    elif kind == "eclipsing_binary":
        P = rng.uniform(0.6, 12); d = rng.uniform(0.03, 0.4); t0 = rng.uniform(0, P); w = rng.uniform(0.08, 0.25)
        f -= transit(t, P, t0, d, w, v_shape=True) + transit(t, P, t0 + P / 2, d * rng.uniform(0.1, 0.8), w, v_shape=True)
    elif kind == "rr_lyrae":
        P = rng.uniform(0.3, 0.8); ph = (t / P) % 1; r = rng.uniform(0.1, 0.2)
        f *= 1 + rng.uniform(0.2, 0.6) * (np.where(ph < r, ph / r, 1 - (ph - r) / (1 - r)) - 0.5)
    elif kind == "cepheid":
        P = rng.uniform(2, 10); ph = 2 * np.pi * t / P
        f *= 1 + rng.uniform(0.1, 0.3) * (np.sin(ph) + 0.3 * np.sin(2 * ph + 0.8) + 0.1 * np.sin(3 * ph + 1.6))
    elif kind == "rotational":
        P = rng.uniform(1, 12); a = rng.uniform(0.003, 0.04) * (1 + 0.3 * np.sin(2 * np.pi * t / 40))
        f *= 1 + a * (np.sin(2 * np.pi * t / P) + 0.4 * np.sin(4 * np.pi * t / P + rng.uniform(0, 6)))
    return t, f, P


if __name__ == "__main__":
    LC_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    counts = {"planet": 160, "eclipsing_binary": 90, "rr_lyrae": 70, "cepheid": 60, "rotational": 80}
    for kind, n in counts.items():
        for i in range(n):
            t, f, P = make(kind)
            sid = f"SIM_{kind}_{i:03d}"
            np.savez_compressed(LC_DIR / f"{sid}.npz", time=t, flux=f, sector=-1)
            rows.append({"star_id": sid, "target": sid, "ra": 0, "dec": 0,
                         "stage1": "planet" if kind == "planet" else "variable",
                         "stage2": kind, "catalog_period": P})
    pd.DataFrame(rows).to_csv(TARGETS_CSV, index=False)
    print(f"Made {len(rows)} SYNTHETIC light curves. For practice only.")
