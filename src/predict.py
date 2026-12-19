
import joblib

from src.config import MODELS, CONFIDENCE_THRESHOLD
from src.features import extract

NICE = {"planet": "Exoplanet candidate", "variable": "Variable star",
        "eclipsing_binary": "Eclipsing binary", "rr_lyrae": "RR Lyrae",
        "cepheid": "Cepheid", "rotational": "Rotational variable"}

_models = {}


def _load(stage):
    if stage not in _models:
        _models[stage] = joblib.load(MODELS / f"{stage}.joblib")
    return _models[stage]


def _probs(bundle, feats):
    x = [[feats[k] for k in bundle["features"]]]
    p = bundle["model"].predict_proba(x)[0]
    return {c: float(v) for c, v in zip(bundle["encoder"].classes_, p)}


def classify(time, flux):
    feats, det = extract(time, flux, return_details=True)
    p1 = _probs(_load("stage1"), feats)
    top1 = max(p1, key=p1.get)
    result = {"features": feats, "details": det, "stage1_probs": p1,
              "stage2_probs": None, "label": None, "confidence": p1[top1], "sure": True}
    if p1[top1] < CONFIDENCE_THRESHOLD:
        result.update(label="Not sure", sure=False)
        return result
    if top1 == "planet":
        result["label"] = NICE["planet"]
        return result
    p2 = _probs(_load("stage2"), feats)
    top2 = max(p2, key=p2.get)
    result["stage2_probs"] = p2
    if p2[top2] < CONFIDENCE_THRESHOLD:
        result.update(label="Variable star (type not sure)", confidence=p1[top1])
    else:
        result.update(label=NICE[top2], confidence=p1[top1] * p2[top2])
    return result
