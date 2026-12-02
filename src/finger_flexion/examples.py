"""Rank held-out ten-second windows and compare both decoders against the glove."""

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from . import evaluation as ev
from .networks import NetDecoder

MODELS = ("GRU", "Ridge")
HZ = ev.FS // ev.BIN
WINDOW, STEP = 10 * HZ, HZ


def recordings(*, rebuilt=False):
    """Load the observed glove, fixed predictions and two ridge-ranked high-gamma channels."""
    folder = ev.RESULTS_DIR / "tables" if rebuilt else ev.ROOT / "report" / "data"
    channels = pd.read_csv(folder / "example_electrodes.csv")
    result = {}
    torch.set_num_threads(min(4, torch.get_num_threads()))
    for s in (1, 2, 3):
        ranked = channels.query("subject == @s")
        y = ev.targets(s, "test")
        fit_sd = ev.targets(s, "fit")[:, ev.SCORED].std(axis=0)
        if rebuilt:
            features = ev.load_features(s, "binned")
            hg = features["hg_test"]
            predictions = {
                m: ev.load_prediction(ev.run_id(s, "LMP+HG", m.lower(), "test"))["y_pred"]
                for m in MODELS
            }
        else:
            with np.load(ev.ROOT / "report" / "inputs" / f"sub{s}.npz") as data:
                hg = data["hg"]
                model = NetDecoder.load(
                    ev.ROOT / "checkpoints" / f"final_sub{s}_LMP+HG_gru_seed0.pt",
                    device=torch.device("cpu"),
                )
                predictions = {
                    "GRU": model.predict(np.stack([data["lmp"], hg], axis=-1)),
                    "Ridge": data["ridge_offline"],
                }
        z = (hg[:, ranked.column.to_numpy()] - ranked["mean"].to_numpy()) / ranked.sd.to_numpy()
        z[np.abs(z) > 10] = 0
        result[s] = (y, predictions, fit_sd, (ranked.electrode.to_numpy(), z))
    return result


def window_scores(s, recording):
    """1. Keep complete windows with appreciable glove movement.
    2. Average the four finger correlations separately for each decoder."""
    glove, predictions, fit_sd, _ = recording
    rows = []
    for start in range(0, len(glove) - WINDOW + 1, STEP):
        sl = slice(start, start + WINDOW)
        observed = glove[sl, ev.SCORED]
        spread = observed.std(axis=0)
        if (spread == 0).any() or (spread / fit_sd).mean() < 0.25:
            continue
        row = {"subject": s, "start": start}
        for model in MODELS:
            predicted = predictions[model][sl, ev.SCORED]
            if not np.isfinite(predicted).all() or (predicted.std(axis=0) == 0).any():
                break
            by_finger = [np.corrcoef(a, b)[0, 1] for a, b in zip(observed.T, predicted.T)]
            row[model] = np.mean(by_finger)
        if all(model in row for model in MODELS):
            rows.append(row)
    return pd.DataFrame(rows)


def pick_examples(windows, model):
    """1. Rank strongest first, then weakest first, breaking ties by subject and time.
    2. Take two from each end, skipping shared bins within a recording."""
    selected = []
    for group, ascending in [("Strong", False), ("Weak", True)]:
        ranked = windows.sort_values([model, "subject", "start"], ascending=[ascending, True, True])
        count = 0
        for row in ranked.to_dict("records"):
            overlap = any(
                row["subject"] == p["subject"] and abs(row["start"] - p["start"]) < WINDOW
                for p in selected
            )
            if overlap:
                continue
            count += 1
            selected.append(dict(row, example=f"{group} {count}", ranked_by=model))
            if count == 2:
                break
        if count != 2:
            raise ValueError(f"Too few non-overlapping windows for {model} ({group}).")
    return pd.DataFrame(selected)


def rank(recordings):
    windows = pd.concat(
        [window_scores(s, recording) for s, recording in recordings.items()], ignore_index=True
    )
    examples = pd.concat([pick_examples(windows, m) for m in MODELS], ignore_index=True)
    examples["start_s"] = examples.start / HZ
    examples["end_s"] = (examples.start + WINDOW) / HZ
    return windows, examples


def plot_examples(ranking, examples, recordings):
    """1. Overlay the measured glove and both fixed predictions for each scored finger.
    2. Align the two leading high-gamma channels beneath the same time intervals."""
    chosen = examples.loc[examples.ranked_by == ranking]
    fig, axes = plt.subplots(5, 4, figsize=(14, 9), sharex="col", sharey="row")
    fig.subplots_adjust(left=0.08, right=0.99, top=0.84, bottom=0.10, hspace=0.23, wspace=0.11)
    fig.suptitle(f"Strong and weak windows for {ranking} decoding", fontsize=17, y=0.98)
    for col, row in enumerate(chosen.itertuples()):
        s, start = row.subject, row.start
        glove, predictions, _, (channels, hg) = recordings[s]
        sl = slice(start, start + WINDOW)
        t = (start + np.arange(WINDOW)) / HZ
        axes[0, col].set_title(
            f"{row.example} · Subject {s}\nGRU r = {row.GRU:.2f}   |   Ridge r = {row.Ridge:.2f}",
            fontsize=10,
            pad=8,
        )
        for i, finger in enumerate(ev.SCORED):
            ax = axes[i, col]
            ax.plot(t, glove[sl, finger], color="#262626", lw=1.8, label="Measured glove")
            ax.plot(
                t, predictions["GRU"][sl, finger], color="#0072B2", lw=1.35, label="GRU (seed 0)"
            )
            ax.plot(t, predictions["Ridge"][sl, finger], color="#C55716", lw=1.15, label="Ridge")
            ax.set_yticks([0, 2, 4])
            ax.set_ylim(-2, 6)
            if col == 0:
                ax.set_ylabel(ev.FINGERS[finger].capitalize())
        ax = axes[-1, col]
        for k, color in enumerate(("#4D7760", "#80548C")):
            ax.plot(t, hg[sl, k], color=color, lw=0.9, label=f"Ch {channels[k]}")
        ax.legend(
            loc="lower left",
            bbox_to_anchor=(0, 1),
            borderaxespad=0,
            fontsize=8,
            frameon=False,
            ncol=2,
        )
        ax.set_xticks(start / HZ + np.array([0, 5, 10]))
        ax.set_xlim(start / HZ, (start + WINDOW) / HZ)
    axes[-1, 0].set_ylabel("High gamma\n(training SD)")
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.axhline(0, color="0.87", lw=0.7, zorder=0)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.95),
        ncol=3,
        frameon=False,
    )
    fig.text(0.017, 0.58, "Flexion (glove units)", rotation=90, va="center")
    fig.supxlabel("Time in test recording (s)", y=0.035)
    return fig
