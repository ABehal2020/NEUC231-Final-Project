"""Network selection and the two appendix cards in the NEUC231 report."""

import json

import pandas as pd
from scipy.io import whosmat

from . import evaluation as ev
from .manuscript import DATA


def network_table(directory=DATA):
    """Select each architecture by its mean validation correlation across subjects."""
    trials = pd.read_csv(directory / "network_search.csv")
    scores = trials.groupby(["arch", "cfg"]).val_r.mean()
    records = []
    for arch in ("gru", "fingerflex", "cnn+transformer", "mlp"):
        winner = scores.loc[arch].idxmax()
        cfg = json.loads(winner)
        trial = trials.query("arch == @arch and cfg == @winner and subject == 1").iloc[0]
        width = str(cfg["d"])
        if "hidden" in cfg:
            width += f" / {cfg['hidden']}"
        records.append(
            {
                "Decoder": {
                    "gru": "GRU",
                    "mlp": "MLP",
                    "fingerflex": "FingerFlex",
                    "cnn+transformer": "CNN+Transformer",
                }[arch],
                "Window (bins)": cfg["window"],
                "Width": width,
                "Dropout": cfg["p"],
                "Learning rate": cfg["lr"],
                "Weight decay": cfg["wd"],
                "λ": cfg["lam"],
                "Parameters (S1)": int(trial.n_params),
            }
        )
    return pd.DataFrame(records).set_index("Decoder")


def model_card(directory=DATA):
    """Performance is seed 0; the multi-seed row averages subjects and random starts."""
    scores = pd.read_csv(directory / "accuracy.csv").query("features == 'LMP+HG'")
    cost = pd.read_csv(directory / "compute.csv").query("features == 'LMP+HG'")
    card = {}
    for model in ("ridge", "gru"):
        runs = scores.query("decoder == @model")
        costs = cost.query("decoder == @model")
        card[{"ridge": "Ridge", "gru": "GRU"}[model]] = {
            "Inputs": "LMP and 70–150 Hz high gamma, every 40 ms",
            "Outputs": "Five finger positions; four scored",
            "Mapping": (
                "Linear readout of 13 bins (520 ms)"
                if model == "ridge"
                else "64-unit projection, 128-unit GRU, last readout of 100 bins (4 s)"
            ),
            "Training": (
                "Validation-selected penalties (S1/S2/S3): 10⁴/10⁵/10⁴; refit on the training recording"
                if model == "ridge"
                else "AdamW, MSE on standardized targets; batch 128, stop on validation r (patience 10; up to 100 epochs)"
            ),
            "Held-out r": f"{runs.r.mean():.3f}",
            "Held-out R²": f"{runs.r2.mean():.3f}",
            "Held-out MSE": f"{runs.mse.mean():.3f}",
            "Chance r (95th percentile)": f"{runs.chance_r95.mean():.3f}",
            "Three-seed test r": (
                f"{runs[['r_seed0', 'r_seed1', 'r_seed2']].mean(axis=1).mean():.3f}"
                if model == "gru"
                else "—"
            ),
            "Parameters across subjects": f"{int(costs.n_params.min()):,}–{int(costs.n_params.max()):,}",
            "Weights (KiB)": f"{costs.param_kb.min():.1f}–{costs.param_kb.max():.1f}",
            "Median CPU step range (ms)": f"{costs.step_ms.min():.3f}–{costs.step_ms.max():.3f}",
            "Intended use": "Offline, within-subject decoding of cued movements",
            "Limitations": "Three subjects; zero-phase filters use future samples; clinical use untested",
        }
    return pd.DataFrame(card).rename_axis("Measure")


def dataset_card():
    """Read recording dimensions from the MATLAB headers without loading signal arrays."""
    channels, train_seconds, test_seconds = [], [], []
    for s in (1, 2, 3):
        shapes = {key: shape for key, shape, _ in whosmat(ev.data_dir() / f"sub{s}_comp.mat")}
        channels.append(str(shapes["train_data"][1]))
        train_seconds.append(str(shapes["train_data"][0] // ev.FS))
        test_seconds.append(str(shapes["test_data"][0] // ev.FS))
    return (
        pd.Series(
            {
                "Source": "BCI Competition IV, dataset 4 (Miller and Schalk)",
                "Participants": "Three people with epilepsy undergoing clinical monitoring",
                "Task": "Cued finger flexion; 2 s of cue alternating with 2 s of rest, 30 cues per finger",
                "ECoG channels (S1 / S2 / S3)": " / ".join(channels),
                "ECoG and glove": "1 kHz subdural ECoG, 0.15–200 Hz hardware passband; 25 Hz glove",
                "Training duration in seconds (S1 / S2 / S3)": " / ".join(train_seconds),
                "Held-out duration in seconds (S1 / S2 / S3)": " / ".join(test_seconds),
                "Within-training split": "Chronological 80/20 with a 1 s gap",
                "Labels": "Thumb, index, middle, ring and little in glove units; ring excluded from scoring",
                "Recording quality": "Training QC drops S1 channel 54 and S2 channels 20 and 37; a test channel in S3 develops an artifact near 140 s",
                "Coverage": "Electrode locations unavailable; open-loop, cued movements only",
            },
            name="Description",
        )
        .to_frame()
        .rename_axis("Field")
    )
