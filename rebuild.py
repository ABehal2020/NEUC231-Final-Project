"""Run the original analysis stages from the competition recordings."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

STAGES = [
    "00_evaluation",
    "01_preprocessing_features",
    "02_linear_decoders",
    "03_neural_decoders",
    "04_comparison",
    "05_cross_subject",
    "06_interpretability",
    "07_closed_loop",
    "08_tradeoffs",
    "09_examples",
    "report_from_rebuild",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=["all", *STAGES],
        help="Earlier stages must have run before their dependents.",
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    env = dict(os.environ, FLEXION_DEVICE=args.device, MPLBACKEND="Agg")
    for stage in STAGES if args.stage == "all" else [args.stage]:
        print(f"Running {stage}", flush=True)
        cmd = [sys.executable, str(root / "scripts" / f"{stage}.py")]
        if stage == "06_interpretability":
            cmd.append("--rebuilt")
        subprocess.run(cmd, check=True, env=env)


if __name__ == "__main__":
    main()
