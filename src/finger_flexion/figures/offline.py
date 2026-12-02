"""Held-out performance and cross-subject calibration."""

import matplotlib.pyplot as plt
import numpy as np

SUBJECTS = (1, 2, 3)
DECODERS = ("ridge", "gru")
COLORS = {"ridge": "C0", "gru": "C1"}
LABELS = {"ridge": "ridge (02)", "gru": "GRU (03)"}


def plot_grid(test, floor, metrics=("r", "r2", "mse")):
    """Grouped bar chart of ridge against the GRU, one panel per metric.

    1. x = subject, then the mean over subjects; one bar per decoder.
    2. On r: the GRU's seed range as an error bar, and each run's chance level (95th percentile) as a tick.
    3. On R² and MSE: 00's train-mean prediction as a dashed tick (R² = 0 is predicting the test mean)."""
    names = {"r": "test r", "r2": "test R²", "mse": "test MSE"}
    groups = [*(f"sub{s}" for s in SUBJECTS), "mean"]
    x, w = np.arange(len(groups)), 0.38
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 3.2))
    for ax, m in zip(axes, metrics):
        for i, d in enumerate(DECODERS):
            g = test[test.decoder == d].set_index("subject").reindex(SUBJECTS)
            v = np.append(g[m].to_numpy(), g[m].mean())
            xi = x + (i - 0.5) * w
            ax.bar(
                xi,
                v,
                w,
                color=COLORS[d],
                label="GRU (03, seed 0; bar: 3-seed range)" if d == "gru" else LABELS[d],
            )
            if m == "r":
                seeds = np.vstack(g.r_seeds.to_list())  # (subjects, seeds)
                lo, hi = (
                    np.append(seeds.min(1), seeds.mean(0).min()),
                    np.append(seeds.max(1), seeds.mean(0).max()),
                )
                if seeds.shape[1] > 1:
                    ax.errorbar(
                        xi,
                        v,
                        yerr=np.clip([v - lo, hi - v], 0, None),
                        fmt="none",
                        ecolor="k",
                        lw=0.8,
                    )
                chance = np.append(g.chance_r95.to_numpy(), g.chance_r95.mean())
                ax.hlines(
                    chance,
                    xi - w / 2,
                    xi + w / 2,
                    color="k",
                    lw=1.5,
                    label="chance (95th pct.)" if i == 0 else None,
                )
        if m != "r":
            f = floor[m].reindex(SUBJECTS).to_numpy()
            ax.hlines(
                np.append(f, f.mean()),
                x - w,
                x + w,
                color="0.3",
                ls="--",
                lw=1,
                label="train mean (00)",
            )
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xticks(x, groups)
        ax.set_title(names[m], fontsize=13)
    handles = {l: h for a in axes for h, l in zip(*a.get_legend_handles_labels())}
    fig.legend(
        handles.values(),
        handles.keys(),
        fontsize=11,
        ncol=len(handles),
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        frameon=False,
    )
    plt.tight_layout()
    return fig


def plot_gain_offset(fingers):
    """r, R², gain and offset for ridge and the GRU, one panel each.

    1. x = subject, then the mean over subjects; one bar per decoder (mean over the 4 scored fingers).
    2. Dots: the single fingers (for 'mean', the subject means).
    3. References: R² = 0 (predicting the test mean); gain 1 (the right size) and a tick at each bar's r, the
       gain that maximizes R² for that shape; offset 0."""
    names = {
        "r": "test r",
        "r2": "test R²",
        "gain": "gain k = SD(pred) / SD(true)",
        "offset": "offset b (SD of truth)",
    }
    groups = [*(f"sub{s}" for s in SUBJECTS), "mean"]
    x, w = np.arange(len(groups)), 0.38
    fig, axes = plt.subplots(1, len(names), figsize=(4 * len(names), 3.2))
    for ax, (m, name) in zip(axes, names.items()):
        for i, d in enumerate(DECODERS):
            f = fingers[fingers.decoder == d]
            per_s = f.groupby("subject")[m].mean().reindex(SUBJECTS)
            v = np.append(per_s.to_numpy(), per_s.mean())
            xi = x + (i - 0.5) * w
            ax.bar(
                xi,
                v,
                w,
                color=COLORS[d],
                alpha=0.85,
                label="GRU (03, seed 0)" if d == "gru" else LABELS[d],
            )
            dots = [f[f.subject == s][m].to_numpy() for s in SUBJECTS] + [per_s.to_numpy()]
            for xx, dd in zip(xi, dots):
                ax.scatter(
                    np.full(len(dd), xx),
                    dd,
                    s=10,
                    color="k",
                    zorder=3,
                    label="single finger" if (i, m, xx) == (0, "r", xi[0]) else None,
                )
            if m == "gain":
                r_ = f.groupby("subject").r.mean().reindex(SUBJECTS)
                ax.hlines(
                    np.append(r_.to_numpy(), r_.mean()),
                    xi - w / 2,
                    xi + w / 2,
                    color="r",
                    lw=1.5,
                    label="best gain (= r)" if i == 0 else None,
                )
        ax.axhline({"gain": 1}.get(m, 0), color="k", lw=0.6, ls="--" if m == "gain" else "-")
        ax.set_xticks(x, groups)
        ax.set_title(name, fontsize=13)
    handles = {l: h for a in axes for h, l in zip(*a.get_legend_handles_labels())}
    fig.legend(
        handles.values(),
        handles.keys(),
        fontsize=12,
        ncol=len(handles),
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        frameon=False,
    )
    plt.tight_layout()
    return fig


def plot_transfer(res):
    """Test correlation by calibration duration. Shading spans the three initializations."""
    SUBJECTS = (1, 2, 3)
    N_SECONDS = sorted(res.seconds.unique())
    ORDER = ["ridge", "scratch", "transfer-frozen", "transfer-tuned", "own-core"]
    STYLE = {
        "ridge": ("C0", "o", "ridge (02 recipe)"),
        "scratch": ("C1", "o", "GRU from scratch (03)"),
        "transfer-frozen": ("C4", "s", "transfer, core frozen"),
        "transfer-tuned": ("C2", "s", "transfer, fine-tuned"),
        "own-core": ("0.5", "^", "control: subject's own core"),
    }
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), sharey=True)
    by = res.groupby(["condition", "target", "seconds"]).r.agg(["mean", "min", "max"])
    for ax, t in zip(axes, ("all", *SUBJECTS)):
        for cond in ORDER:
            c, mk, lab = STYLE[cond]
            if t == "all":
                g = res[res.condition == cond].groupby("seconds").r.mean()
                ax.plot(
                    g.index,
                    g.values,
                    marker=mk,
                    c=c,
                    lw=2,
                    ls="--" if cond == "own-core" else "-",
                    label=lab,
                )
            else:
                g = by.loc[(cond, t)]
                ax.plot(
                    g.index,
                    g["mean"],
                    marker=mk,
                    c=c,
                    lw=1.5,
                    ls="--" if cond == "own-core" else "-",
                )
                if cond != "ridge":
                    ax.fill_between(g.index, g["min"], g["max"], color=c, alpha=0.12, lw=0)
        ax.set_xscale("log")
        ax.set_xticks(N_SECONDS, [str(n) for n in N_SECONDS])
        ax.set(
            xlabel="new-subject training data (s)",
            title="mean of 3 subjects" if t == "all" else f"subject {t} (band: seed range)",
        )
        ax.axhline(0, c="0.8", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("test r")
    axes[0].legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout()
    return fig
