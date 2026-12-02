"""Define the chronological split, the four scored fingers and the training-mean baseline."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from finger_flexion import evaluation as ev  # split, metrics, chance level, run log (see 00)

NB = "00_evaluation"  # ev.log_run writes to outputs/runs/<NB>.csv

# Baseline: predict the training mean

for s in (1, 2, 3):
    pred = np.tile(ev.targets(s, "train").mean(0), (len(ev.targets(s, "test")), 1))
    ev.log_run(s, "none", "train-mean", "test", pred, notebook=NB, causal=True, n_params=5)
