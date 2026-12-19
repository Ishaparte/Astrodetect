# AstroDetect: build guide

Telling exoplanets apart from variable stars using TESS light curves.
This folder already contains working code for every step in your Round 1 deck.
Your job over the next two days: **run it on real NASA data, understand every
step, improve it a little, and prepare a strong demo.**

```
astrodetect/
├── app.py                 the Streamlit web app (step 6)
├── requirements.txt
├── src/
│   ├── config.py          all settings in one place
│   ├── build_catalog.py   step 1: list of labelled stars
│   ├── download.py        step 2: download light curves
│   ├── features.py        step 3: light curve -> 20 numbers (the heart)
│   ├── make_dataset.py    step 4: features for every star
│   ├── train.py           step 5: train + test both models
│   ├── predict.py         used by the app
│   └── synthetic.py       PRACTICE ONLY: fake data for offline testing
├── data/   models/   reports/   demo/     (filled when you run the steps)
```


## Part A: setup and a practice run 

### On your laptop
```bash
python -m venv venv
venv\Scripts\activate          # Windows   (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
```

### Practice with fake data first
This checks that everything works before you spend time downloading.
```bash
python -m src.synthetic        # makes 460 fake light curves
python -m src.make_dataset     # ~1 minute
python -m src.train            # ~10 seconds
streamlit run app.py           # opens in your browser
```
Click through the demo stars. Scores will be ~100% because fake data is easy.
**Real data will score lower, which is normal.** Never show the fake results as real.

When done: **delete the `data/`, `models/`, `reports/` and `demo/` folders.**

### While it runs, read `src/features.py` slowly
This is what the judges will ask about. Each feature, in plain words:

| Feature | What it measures | Helps tell apart |
|---|---|---|
| `amp` | brightness range (2nd–98th percentile) | planets (<2%) vs RR Lyrae/Cepheids (10–60%) |
| `skew` | are there more dips than bumps? | transits/eclipses (negative) vs pulsators |
| `ls_period`, `ls_power` | best period of smooth repeating waves (Lomb–Scargle) | pulsators, rotators |
| `rise_frac` | how much of the cycle is spent getting brighter | RR Lyrae rise fast (~0.15) |
| `flat_std_ratio` | how much variation is left after removing slow trends | rotators/Cepheids (low) |
| `bls_period`, `bls_depth`, `bls_duration`, `bls_snr` | best box-shaped dip (Box Least Squares) | planets |
| `bls_odd_even` | do odd and even dips have the same depth? | **planets: yes; eclipsing binaries: often no** |
| `bls_secondary` | is there a dip half-way between the main dips? | **eclipsing binaries: yes; planets: no** |
| `duration_vs_period` | dip length relative to orbit | EBs have long eclipses |

The two bold rows are your answer to "how do you stop eclipsing binaries
looking like planets?", the problem on your slide 2.

---

## Part B: real NASA data (Colab)

1. Zip this folder, open https://colab.research.google.com, upload the zip, then run:
```python
!unzip -q astrodetect.zip -d /content && %cd /content/astrodetect
!pip install -q -r requirements.txt
```

2. **Step 1: catalogue** (~1 min)
```python
!python -m src.build_catalog
```
You should see a few hundred planets and up to 250 stars per variable type.
- Planets come from the NASA Exoplanet Archive TOI table (`CP`/`KP` = confirmed / known planet).
- Variable stars come from the AAVSO VSX catalogue (types EA/EB, RRAB/RRC, DCEP, ROT/BY).

3. **Step 2: download** (start small!)
```python
!python -m src.download --limit 20     # 20 per class, about 5 minutes: check it works
!python -m src.download                # everything, 30-90 minutes; safe to re-run
```
Many variable stars have no TESS light curve; that's expected. Aim for **at least
80 per class**. If a class is short, raise its number in `config.py`
(`N_PER_VARIABLE_TYPE`, `MAX_MAG` to 12) and run steps 1–2 again (already
downloaded stars are skipped).

**Save your work** (Colab deletes files when it disconnects):
```python
!zip -qr lc_backup.zip data
from google.colab import files; files.download("lc_backup.zip")
```

4. **Step 3–4: features** (~5–15 min)
```python
!python -m src.make_dataset
```

5. **Step 5: train and test**
```python
!python -m src.train
```
It compares Logistic Regression, Random Forest and XGBoost with 5-fold
cross-validation on the training stars, picks the best, and tests it **once**
on the 20% of stars it has never seen. Results go to `reports/`:
`metrics.json`, confusion matrices, feature-importance charts, `stage1_mistakes.csv`.

6. Download the results to your laptop:
```python
!zip -qr results.zip models reports demo data/features.csv
files.download("results.zip")
```
Unzip into your laptop's `astrodetect/` folder and run `streamlit run app.py`.

---

## Part C: improve 

Look before you change anything:
1. Open `reports/stage_1_confusion.png`. Which class gets confused with which?
2. Open `reports/stage1_mistakes.csv`. Load a few of those stars in the app (Search → TIC ID or the RA/Dec).
   Why did the model fail? Too noisy? Only one dip in the sector? Wrong label in the catalogue?
3. Open `reports/stage_1_features.png`. Do the top features make physical sense?
   **Warning sign:** if `mad` or `std` (noise) is the top feature, the model may be
   learning "brightness of the star" instead of physics. Mention this honestly if you see it.

Quick wins, in order:
- **More data** for the weakest class (raise numbers in `config.py`).
- **Add a feature**, e.g. dip shape: compare depth at the centre vs edges of the folded dip (U vs V shape). Add it to `extract()` **and** `FEATURE_NAMES`.
- **Tune the threshold** `CONFIDENCE_THRESHOLD` (0.6): higher = more "Not sure", fewer wrong answers.
- Optional, only if everything else works: a 1D CNN on the folded light curve. Don't start this before Day 2 afternoon.

Re-run `make_dataset` (only if you changed features) and `train`, and write down
the before/after scores. That comparison is a great slide.

---

## Part D: the app 

`streamlit run app.py` gives you three ways to load a star:
- **Demo stars**: test-set stars picked by `train.py` (some right, some wrong).
- **Search a TESS star**: type a TIC ID (needs internet).
- **Upload CSV**: columns `time` (days) and `flux`.

Try famous stars live: planets like `WASP-18`, `WASP-121`, `KELT-9`, `TOI-270`; an
RR Lyrae like `RR Lyr`; Cepheid `beta Dor`; eclipsing binary `Algol`
(very bright stars may give odd results; that's a good discussion point).
Check that each has a TESS light curve before your demo, and check `data/targets.csv`:
if a star was in the training set, say so (or pick one that wasn't).

**Deploy (optional, 20 min):** push the folder (including `models/`, `reports/`, `demo/`)
to GitHub, then create an app at https://share.streamlit.io pointing to `app.py`.

---

## Part E: Result

Your Round 1 deck promised four things. Collect them from `reports/`:

| Promise | Where it is |
|---|---|
| Scores on unseen stars | `metrics.json` → `test_macro_f1`, per-class precision/recall |
| Right and wrong examples | demo stars in the app + `stage1_mistakes.csv` |
| Confusion matrices | `reports/stage_*_confusion.png` |
| Model size and speed | `metrics.json` → `model_size_kb`; app shows analysis time |

**Demo flow (3 minutes):** a planet the model gets right (show the yellow dips and
odd/even ≈ 0) → an eclipsing binary it correctly rejects (secondary eclipse) →
an RR Lyrae (Stage 2) → one mistake or "Not sure" case and why → the confusion matrix.

**Be ready to answer:**
- *Why split by star?* Otherwise the test set contains stars the model has already seen, and the score is inflated.
- *Why 30-minute bins?* So 2-minute and full-frame data look the same, and so the model can't cheat by recognising the data type.
- *Does a "planet" answer mean a confirmed planet?* No, it's a candidate; confirmation needs follow-up observations.
- *Why Random Forest/XGBoost and not deep learning?* Small labelled dataset, features we can explain, runs on a laptop in milliseconds.
- *Limitations:* one TESS sector per star (periods > ~13 days are missed), catalogue labels can be wrong, planets and variables come from different catalogues.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `build_catalog` fails on the TOI query | The archive may be busy; retry. If the column names changed, open the URL in `get_planets()` in a browser to check. |
| VizieR timeout | Retry; or lower `N_PER_VARIABLE_TYPE`. |
| Downloads very slow | Use `--workers 10` in Colab; run overnight; it resumes where it stopped. |
| `Can't get attribute ...` when loading the model | Always run scripts as `python -m src.xxx` from the project folder. |
| Model always says "Not sure" | Lower `CONFIDENCE_THRESHOLD`, or you have too little training data. |
| One class has < 30 stars | Raise `MAX_MAG` to 12 or 12.5 and download again. |

Data: NASA MAST (mast.stsci.edu) · NASA Exoplanet Archive (exoplanetarchive.ipac.caltech.edu) ·
AAVSO VSX via VizieR (vizier.cds.unistra.fr) · Lightkurve (docs.lightkurve.org)
