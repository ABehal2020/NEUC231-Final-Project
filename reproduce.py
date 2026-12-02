"""Replay the saved decoders and regenerate the NEUC231 report figures and tables."""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from finger_flexion import evaluation as ev
from finger_flexion.cards import network_table, model_card, dataset_card
from finger_flexion.manuscript import accuracy_table, figures, systems_table
from finger_flexion.replay import check_replay, replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda", "auto"))
    args = parser.parse_args()
    out = ev.RESULTS_DIR / "report"
    out.mkdir(parents=True, exist_ok=True)
    scores = replay(args.device)
    check_replay(scores)
    scores.to_csv(out / "checkpoint_scores.csv", index=False)
    for name, table in [
        ("network_configurations", network_table()),
        ("decoder_accuracy", accuracy_table()),
        ("causal_systems", systems_table()),
        ("model_card", model_card()),
        ("dataset_card", dataset_card()),
    ]:
        table.to_csv(out / f"{name}.csv")
        print(table.round(3).to_string(na_rep="—"), end="\n\n")
    for name, figure in figures():
        figure.savefig(
            out / f"{name}.png", dpi=160 if name == "examples" else 150, bbox_inches="tight"
        )
        plt.close(figure)
    print(f"Verified {len(scores)} subject-level runs. Wrote ten figures and five tables to {out}.")


if __name__ == "__main__":
    main()
