"""Recreate the GRU and ridge examples and their scores after stages 02, 03 and 06."""

import sys
from pathlib import Path
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from finger_flexion import evaluation as ev
from finger_flexion.examples import recordings, rank, plot_examples

if __name__ == "__main__":
    data = recordings(rebuilt=True)
    windows, selected = rank(data)
    folder = ev.RESULTS_DIR / "tables"
    folder.mkdir(parents=True, exist_ok=True)
    selected.to_csv(folder / "example_windows.csv", index=False)
    ev.FIG_DIR.mkdir(parents=True, exist_ok=True)
    for model, stem in [("GRU", "examples"), ("Ridge", "examples_ridge")]:
        figure = plot_examples(model, selected, data)
        figure.savefig(ev.FIG_DIR / f"{stem}.png", dpi=160, bbox_inches="tight")
        plt.close(figure)
    print(f"{len(windows)} eligible windows across three subjects.")
