"""Compare ridge and GRU predictions on local motor potential plus high gamma. The second figure separates timing agreement from errors in movement amplitude and baseline."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from finger_flexion import evaluation as ev  # split, metrics, chance level, run log (see 00)

NB = "04_comparison"  # reads the run logs only; this notebook logs nothing

SUBJECTS = (1, 2, 3)
FEATURES = "LMP+HG"  # the input both decoders read
DECODERS = {
    "ridge": "02_linear_decoders",  # decoder → the notebook that logged it
    "gru": "03_neural_decoders",
}
COLORS = {"true": "k", "ridge": "C0", "gru": "C1"}
LABELS = {"true": "true (glove)", "ridge": "ridge (02)", "gru": "GRU (03)"}
SCORED = [ev.FINGERS[j] for j in ev.SCORED]  # thumb, index, middle, little


def seed_r(notes):
    """Every seed's test r from 03's notes ('test r by seed 0.480/0.501/0.517; ...'), as a list of floats."""
    return [float(x) for x in notes.split(";")[0].removeprefix("test r by seed ").split("/")]


ALL = ev.load_runs()
runs = pd.concat(
    [
        ALL.query("notebook == @nb and decoder == @d and features == @FEATURES")
        for d, nb in DECODERS.items()
    ],
    ignore_index=True,
)
runs["r_seeds"] = [
    seed_r(n) if d == "gru" else [r] for d, n, r in zip(runs.decoder, runs.notes, runs.r)
]  # ridge is deterministic
runs["r_3seeds"] = runs.r_seeds.map(np.mean)
test = runs.query('split == "test"')
floor = ALL.query('notebook == "00_evaluation" and split == "test"').set_index(
    "subject"
)  # train-mean prediction (00)

# Headline figure: ridge vs GRU

from finger_flexion.figures.offline import plot_grid

fig = plot_grid(test, floor)
ev.FIG_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(ev.FIG_DIR / "04_comparison.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# Why r and R² disagree: gain and offset


def gain_offset(s, d):
    """r, gain and offset per scored finger for one subject's logged test prediction, and R² rebuilt from them.

    1. Load y_true and y_pred with ev.load_prediction; keep the rows where the prediction exists (as ev.score).
    2. Per scored finger: r, gain k = SD(pred) / SD(true), offset b = (mean(pred) − mean(true)) / SD(true).
    3. R² = r² − (k − r)² − b²: shape ceiling, minus gain cost, minus offset cost.
    Returns a DataFrame with one row per finger."""
    p = ev.load_prediction(ev.run_id(s, FEATURES, d, "test"))
    y, yp = p["y_true"].astype(float), p["y_pred"].astype(float)
    keep = np.isfinite(yp).all(1)
    y, yp = y[keep][:, ev.SCORED], yp[keep][:, ev.SCORED]
    r = np.array([np.corrcoef(y[:, j], yp[:, j])[0, 1] for j in range(y.shape[1])])
    k = yp.std(0) / y.std(0)
    b = (yp.mean(0) - y.mean(0)) / y.std(0)
    return pd.DataFrame(
        dict(
            decoder=d,
            subject=s,
            finger=SCORED,
            r=r,
            r2=r**2 - (k - r) ** 2 - b**2,
            gain=k,
            offset=b,
            ceiling=r**2,
            gain_cost=(k - r) ** 2,
            offset_cost=b**2,
        )
    )


fingers = pd.concat([gain_offset(s, d) for d in DECODERS for s in SUBJECTS], ignore_index=True)
by_subject = fingers.groupby(["decoder", "subject"], sort=False).mean(numeric_only=True)

logged = test.set_index(["decoder", "subject"]).r2
print(
    f"R² rebuilt from r, k, b matches the run log to {np.abs(by_subject.r2 - logged.reindex(by_subject.index)).max():.0e}"
)

from finger_flexion.figures.offline import plot_gain_offset

table_dir = ev.RESULTS_DIR / "tables"
table_dir.mkdir(parents=True, exist_ok=True)
fingers.to_csv(table_dir / "04_gain_offset.csv", index=False)
fig = plot_gain_offset(fingers)
ev.FIG_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(ev.FIG_DIR / "04_gain_offset.png", dpi=150, bbox_inches="tight")
plt.close(fig)
