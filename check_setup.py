
import platform
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ok = True


def step(name, fn):
    global ok
    try:
        out = fn()
        print(f"[ OK ] {name}" + (f"  ->  {out}" if out else ""))
    except Exception:
        ok = False
        print(f"[FAIL] {name}")
        traceback.print_exc()
        print()


print(f"Python {sys.version.split()[0]} on {platform.system()}\n")

def versions():
    import numpy, sklearn, xgboost, joblib, scipy, astropy
    return (f"numpy {numpy.__version__}, scikit-learn {sklearn.__version__}, xgboost {xgboost.__version__}, "
            f"joblib {joblib.__version__}, scipy {scipy.__version__}, astropy {astropy.__version__}")
step("libraries import", versions)

for f in sorted((ROOT / "models").glob("*.joblib")):
    def load(f=f):
        import joblib
        b = joblib.load(f)
        return f"{f.stat().st_size // 1024} KB, model = {type(b['model']).__name__}"
    step(f"load {f.relative_to(ROOT)}", load)

demo = sorted((ROOT / "demo").glob("*.npz"))
print(f"\n{len(demo)} demo light curves found")
for f in demo:
    def read(f=f):
        import numpy as np
        d = np.load(f)
        return f"{len(d['time'])} points"
    step(f"read {f.name}", read)

if demo:
    def run():
        import numpy as np
        sys.path.insert(0, str(ROOT))
        from src.predict import classify
        d = np.load(demo[0])
        r = classify(d["time"], d["flux"])
        return f"{r['label']} ({r['confidence']:.0%})"
    step(f"classify {demo[0].name}", run)

print("\nALL GOOD - the app should work." if ok else "\nSomething failed - copy everything above and send it.")