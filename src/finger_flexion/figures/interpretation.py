"""Frequency and lag attribution, and class separation on validation recordings."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from .. import evaluation as ev

SUBJECTS = (1, 2, 3)
CLASSES = ["rest", *ev.FINGERS]


def plot_saliency_profiles(profiles):
    """Where in frequency and in time the Wavelet30 GRU looks, per subject (mean over scored fingers).

    1. Frequency profile: Σ|attribution| over window bins and electrodes, as a share of the total; the dashed
       line is an equal share for every frequency.
    2. Lag profile: Σ|attribution| over electrodes and frequencies per window bin, as a share of the total;
       lag 0 is the predicted bin."""
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
    for s in SUBJECTS:
        frequency = profiles.query("subject == @s and axis == 'frequency'")
        lag = profiles.query("subject == @s and axis == 'lag'")
        ax[0].plot(frequency.position, frequency.share, marker="o", ms=3, label=f"sub{s}")
        ax[1].plot(lag.position, lag.share, label=f"sub{s}")
    ax[0].axvspan(70, 150, color="0.9", zorder=0, label="high gamma (70–150 Hz)")
    ax[0].axhline(
        1 / profiles.query("axis == 'frequency'").position.nunique(),
        color="k",
        lw=0.8,
        ls="--",
        label="equal share",
    )
    ax[0].set_xscale("log")
    ax[0].set_xlabel("frequency (Hz)")
    ax[0].set_ylabel("share of |IG|")
    ax[0].set_title("frequency profile", fontsize=11)
    ax[1].set_xlabel("lag (ms before the predicted bin)")
    ax[1].set_ylabel("share of |IG|")
    ax[1].set_title("lag profile", fontsize=11)
    ax[0].legend(fontsize=8)
    ax[1].legend(fontsize=8)
    plt.tight_layout()
    return fig


def plot_separation(distances):
    """Class-separation matrices (distance / shuffled distance): rows = space, columns = subject.

    1. One heatmap per (space, subject) on a shared colour scale centred on 1; the diagonal is empty.
    2. Write each ratio in its cell."""
    SEP = {
        (sub, name): group.pivot(index="class_a", columns="class_b", values="ratio").reindex(
            index=CLASSES, columns=CLASSES
        )
        for (sub, name), group in distances.groupby(["subject", "space"], sort=False)
    }
    spaces = list(dict.fromkeys(name for _, name in SEP))
    vmax = max(
        np.nanmax(np.abs(np.log(R.to_numpy()))) for R in SEP.values()
    )  # symmetric around 1 on a log scale
    vmin, vmax = np.exp(-vmax), np.exp(vmax)
    fig, ax = plt.subplots(
        len(spaces),
        len(SUBJECTS),
        figsize=(4.2 * len(SUBJECTS), 3.8 * len(spaces)),
        constrained_layout=True,
    )
    for c, s in enumerate(SUBJECTS):
        for r, name in enumerate(spaces):
            R = SEP[(s, name)].to_numpy()
            im = ax[r, c].imshow(R, cmap="RdBu_r", norm=LogNorm(vmin, vmax))
            for (i, j), v in np.ndenumerate(R):
                if np.isfinite(v):
                    ax[r, c].text(
                        j,
                        i,
                        f"{v:.1f}",
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="w" if abs(np.log(v)) > 0.6 * np.log(vmax) else "k",
                    )
            ax[r, c].set_xticks(range(len(CLASSES)), CLASSES, rotation=45, fontsize=8)
            ax[r, c].set_yticks(range(len(CLASSES)), CLASSES, fontsize=8)
            ax[r, c].set_title(f"sub{s}: {name}", fontsize=11)
    fig.colorbar(im, ax=ax, shrink=0.6, label="sliced Wasserstein / time-shifted labels")
    return fig
