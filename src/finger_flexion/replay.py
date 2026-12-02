"""Replay the reported GRUs and FingerFlex models and score the archived ridge predictions on the competition labels."""

import numpy as np
import pandas as pd
import torch

from . import evaluation as ev
from .manuscript import read
from .networks import NetDecoder, resolve_device


def replay(device="cpu"):
    """Return one test score per subject, feature set, decoder and seed."""
    device = resolve_device(device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    rows = []
    for subject in (1, 2, 3):
        y = ev.targets(subject, "test")
        with np.load(ev.ROOT / "report" / "inputs" / f"sub{subject}.npz") as inputs:
            for features, key, seeds in [
                ("LMP+HG", "offline", range(3)),
                ("HG-causal", "causal", [0]),
            ]:
                x = (
                    np.stack([inputs["lmp"], inputs["hg"]], axis=-1)
                    if features == "LMP+HG"
                    else inputs["hg_causal"][..., None]
                )
                run = {"subject": subject, "features": features}
                ridge = ev.score(y, inputs[f"ridge_{key}"])
                rows.append(dict(**run, decoder="ridge", seed=0, **ridge))
                for seed in seeds:
                    path = (
                        ev.ROOT / "checkpoints" / f"final_sub{subject}_{features}_gru_seed{seed}.pt"
                    )
                    model = NetDecoder.load(path, device=device)
                    rows.append(
                        dict(**run, decoder="gru", seed=seed, **ev.score(y, model.predict(x)))
                    )
                if features == "LMP+HG":
                    for seed in range(3):
                        path = (
                            ev.ROOT
                            / "checkpoints"
                            / f"final_sub{subject}_{features}_fingerflex_seed{seed}.pt"
                        )
                        model = NetDecoder.load(path, device=device)
                        rows.append(
                            dict(
                                **run,
                                decoder="fingerflex",
                                seed=seed,
                                **ev.score(y, model.predict(x)),
                            )
                        )
    return pd.DataFrame(rows)


def check_replay(scores):
    """Compare full-precision seed-0 metrics and the other seeds' published three-decimal r."""
    keys = ["subject", "features", "decoder"]
    logged = read("accuracy").set_index(keys)
    first = scores[scores.seed == 0].set_index(keys)
    metrics = ["r", "r2", "mse"]
    np.testing.assert_allclose(first[metrics], logged.loc[first.index, metrics], atol=2e-5, rtol=0)
    for seed in (1, 2):
        other = scores[scores.seed == seed].set_index(keys)
        np.testing.assert_allclose(
            other.r, logged.loc[other.index, f"r_seed{seed}"], atol=0.00052, rtol=0
        )
