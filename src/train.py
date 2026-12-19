
import json
import shutil
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupShuffleSplit, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix, ConfusionMatrixDisplay,
                             f1_score, accuracy_score)
from xgboost import XGBClassifier

from src.config import FEATURES_CSV, MODELS, REPORTS, DEMO, LC_DIR, RANDOM_STATE
from src.features import FEATURE_NAMES, signed_log

warnings.filterwarnings("ignore")


def candidates(n_classes):
    log = FunctionTransformer(signed_log)
    return {
        "Logistic Regression": make_pipeline(log, StandardScaler(),
                                             LogisticRegression(max_iter=3000, class_weight="balanced")),
        "Random Forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=2,
                                                class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.08, subsample=0.9,
                                 colsample_bytree=0.8, random_state=RANDOM_STATE, n_jobs=-1,
                                 eval_metric="mlogloss" if n_classes > 2 else "logloss"),
    }


def run_stage(name, df, label_col):
    print(f"\n========== {name} ==========")
    print(df[label_col].value_counts().to_string())
    X = df[FEATURE_NAMES].values
    enc = LabelEncoder().fit(df[label_col])
    y = enc.transform(df[label_col])

    # Split BY STAR: each star appears in train OR test, never both.
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    tr, te = next(split.split(X, y, groups=df.star_id))

    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    scores = {}
    for mname, model in candidates(len(enc.classes_)).items():
        s = cross_val_score(model, X[tr], y[tr], cv=cv, scoring="f1_macro")
        scores[mname] = float(s.mean())
        print(f"  {mname:20s} CV macro-F1 = {s.mean():.3f} ± {s.std():.3f}")
    best_name = max(scores, key=scores.get)
    model = candidates(len(enc.classes_))[best_name].fit(X[tr], y[tr])
    print(f"  -> best: {best_name}")

    t0 = time.perf_counter()
    pred = model.predict(X[te])
    infer_ms = (time.perf_counter() - t0) / len(te) * 1000
    labels = list(enc.classes_)
    rep = classification_report(y[te], pred, target_names=labels, output_dict=True, zero_division=0)
    print(classification_report(y[te], pred, target_names=labels, zero_division=0))

    # confusion matrix picture for the presentation
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay(confusion_matrix(y[te], pred), display_labels=labels).plot(
        ax=ax, cmap="Purples", colorbar=False, xticks_rotation=30)
    ax.set_title(f"{name}: test stars ({best_name})")
    fig.tight_layout(); fig.savefig(REPORTS / f"{name.lower().replace(' ', '_')}_confusion.png", dpi=160)
    plt.close(fig)

    # which features mattered most (tree models only)
    clf = model[-1] if hasattr(model, "steps") else model
    if hasattr(clf, "feature_importances_"):
        imp = pd.Series(clf.feature_importances_, index=FEATURE_NAMES).sort_values()
        fig, ax = plt.subplots(figsize=(5.5, 5))
        imp.tail(12).plot.barh(ax=ax, color="#7b61ff")
        ax.set_title(f"{name}: most useful features")
        fig.tight_layout(); fig.savefig(REPORTS / f"{name.lower().replace(' ', '_')}_features.png", dpi=160)
        plt.close(fig)

    test_df = df.iloc[te].assign(pred=enc.inverse_transform(pred))
    metrics = {
        "model": best_name, "cv_macro_f1": scores,
        "test_accuracy": accuracy_score(y[te], pred),
        "test_macro_f1": f1_score(y[te], pred, average="macro"),
        "per_class": {k: rep[k] for k in labels},
        "n_train_stars": int(len(tr)), "n_test_stars": int(len(te)),
        "inference_ms_per_star_model_only": infer_ms,
    }
    return {"model": model, "encoder": enc, "features": FEATURE_NAMES}, metrics, test_df


if __name__ == "__main__":
    for d in (MODELS, REPORTS, DEMO):
        d.mkdir(exist_ok=True)
    df = pd.read_csv(FEATURES_CSV)

    s1, m1, test1 = run_stage("Stage 1", df, "stage1")
    s2, m2, test2 = run_stage("Stage 2", df[df.stage1 == "variable"], "stage2")

    joblib.dump(s1, MODELS / "stage1.joblib")
    joblib.dump(s2, MODELS / "stage2.joblib")
    size_kb = sum((MODELS / f).stat().st_size for f in ("stage1.joblib", "stage2.joblib")) / 1024
    metrics = {"stage1": m1, "stage2": m2, "model_size_kb": size_kb}
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # right and wrong examples from the test set -> for slides and the app's demo list
    wrong = test1[test1.stage1 != test1.pred]
    wrong.to_csv(REPORTS / "stage1_mistakes.csv", index=False)
    picks = pd.concat([test1[test1.stage1 == test1.pred].groupby("stage2").head(2), wrong.head(3)])
    for sid in picks.star_id:
        shutil.copy(LC_DIR / f"{sid}.npz", DEMO / f"{sid}.npz")
    picks[["star_id", "target", "stage1", "stage2", "pred"]].to_csv(DEMO / "demo_stars.csv", index=False)

    print(f"\nModel size: {size_kb:.0f} KB  |  Stage 1 test F1 {m1['test_macro_f1']:.3f}"
          f"  |  Stage 2 test F1 {m2['test_macro_f1']:.3f}")
    print("Pictures and numbers for your slides are in reports/")
