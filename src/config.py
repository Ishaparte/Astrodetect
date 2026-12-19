from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
LC_DIR = DATA / "lc"            # one .npz file per star (time, flux)
TARGETS_CSV = DATA / "targets.csv"
FEATURES_CSV = DATA / "features.csv"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
DEMO = ROOT / "demo"

# How many stars to ask the catalogues for, per class.
# Not every star has TESS data, so we ask for more than we need.
N_PLANETS = 400
N_PER_VARIABLE_TYPE = 250
MAX_MAG = 11.5                  # only bright stars: cleaner light curves

# Variable star types we use (VSX catalogue codes -> our label)
VSX_TYPES = {
    "eclipsing_binary": ["EA", "EB"],
    "rr_lyrae": ["RRAB", "RRC"],
    "cepheid": ["DCEP", "CEP"],
    "rotational": ["ROT", "BY"],
}

# Light-curve preparation
BIN_DAYS = 30 / 60 / 24         # bin everything to 30 minutes, so every star looks alike
FLATTEN_WINDOW_DAYS = 0.75      # for removing slow trends before searching for dips
MIN_PERIOD, MAX_PERIOD = 0.3, 13.0  # days; one TESS sector is ~27 days

# Below this confidence the app answers "Not sure"
CONFIDENCE_THRESHOLD = 0.60
RANDOM_STATE = 42
