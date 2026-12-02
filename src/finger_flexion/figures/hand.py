"""Streaming pipeline, virtual hand geometry and finger selection."""

import matplotlib.pyplot as plt
import numpy as np

from .. import evaluation as ev

SUBJECTS = (1, 2, 3)
COLORS = {"true": "k", "ridge": "C0", "gru": "C1"}
LABELS = {"true": "true hand (glove)", "ridge": "ridge (02)", "gru": "GRU (03)"}

FINGER_GEOM = {
    0: ((-1.25, 0.35), 128, (0.95, 0.75)),  # finger: base (x, y), direction (°), segment lengths
    1: ((-0.85, 1.95), 97, (1.0, 0.65, 0.45)),
    2: ((-0.28, 2.10), 90, (1.1, 0.72, 0.5)),
    3: ((0.28, 2.00), 84, (1.0, 0.65, 0.45)),
    4: ((0.80, 1.75), 77, (0.8, 0.5, 0.4)),
}
JOINT_RANGE = (
    80,
    90,
    60,
)  # degrees at full flexion: knuckle, middle and end joint (thumb: the first two)
PALM = np.array([(-1.25, 0.35), (-0.95, 2.0), (0.95, 1.85), (0.95, -0.3), (-0.9, -0.3)])


def finger_points(f, e):
    """Joint positions of finger f seen from above at flexion level e: each segment's projected length shrinks with
    the cosine of its cumulative bend angle."""
    (x, y), deg, lengths = FINGER_GEOM[f]
    u = np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])
    pts, phi = [np.array([x, y])], 0.0
    for L, rng in zip(lengths, JOINT_RANGE):
        phi += rng * min(e, 1)
        pts.append(pts[-1] + u * L * np.cos(np.radians(phi)))
    return np.array(pts)


def draw_hand(ax, e, color="k", lw=2, alpha=1.0, palm=True):
    """Top-down stick hand for the flexion levels e (5,)."""
    if palm:
        ax.fill(*PALM.T, color="0.92", zorder=0)
    for f in range(5):
        p = finger_points(f, e[f])
        ax.plot(*p.T, color=color, lw=lw, alpha=alpha, solid_capstyle="round")
        ax.plot(*p[-1], "o", color=color, ms=lw + 2, alpha=alpha)
    ax.set_xlim(-2.6, 1.7)
    ax.set_ylim(-0.4, 4.6)
    ax.set_aspect("equal")
    ax.axis("off")


def plot_hand(window):
    """Draw calibrated flexion and hand poses at the peaks in the selected window."""
    subject = window.subject.iloc[0]
    t = window.loc[window.hand == "true", "bin"].to_numpy()
    values = {
        name: rows.sort_values("bin")[list(ev.FINGERS)].to_numpy()
        for name, rows in window.groupby("hand")
    }
    glove = values["true"]
    snaps = sorted(t[glove[:, f].argmax()] for f in ev.SCORED if glove[:, f].max() > 0.5)
    fig = plt.figure(figsize=(10, 8.5))
    outer = fig.add_gridspec(2, 1, height_ratios=(4, 2.6), hspace=0.22)
    top, bottom = outer[0].subgridspec(4, 1, hspace=0.35), outer[1].subgridspec(1, len(snaps))
    for i, f in enumerate(ev.SCORED):
        ax = fig.add_subplot(top[i])
        for k in ("true", "ridge", "gru"):
            ax.plot(
                t / 25,
                values[k][:, f],
                color=COLORS[k],
                lw=1.6 if k == "true" else 1.1,
                label=LABELS[k],
            )
        for j, ts in enumerate(snaps):
            ax.axvline(ts / 25, color="0.6", ls=":", lw=0.8)
            if i == 0:
                ax.text(ts / 25, 1.25, "ABCD"[j], ha="center", fontsize=9)
        ax.set_ylabel(ev.FINGERS[f], fontsize=8)
        ax.set_ylim(-0.05, 1.2)
        ax.tick_params(labelsize=7, labelbottom=(i == 3))
        if i == 0:
            ax.legend(fontsize=7, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.55))
    ax.set_xlabel(
        f"time in sub{subject} test recording (s); flexion level: 0 = rest, 1 = full", fontsize=8
    )
    for j, ts in enumerate(snaps):
        ax = fig.add_subplot(bottom[j])
        draw_hand(ax, values["true"][ts - t[0]], color="0.55", lw=6, alpha=0.45)
        for k in ("ridge", "gru"):
            draw_hand(ax, values[k][ts - t[0]], color=COLORS[k], lw=1.6, palm=False)
        ax.set_title(f"{'ABCD'[j]} · {ts / 25:.1f} s", fontsize=9)
    fig.text(
        0.5,
        0.06,
        "snapshots: true hand (thick grey), ridge (blue), GRU (orange)",
        ha="center",
        fontsize=8,
    )
    return fig


def plot_task(task):
    """Success, time to target and tracking accuracy as extra latency increases."""
    now = task[task.latency_ms == 0]
    lat = task.groupby(["hand", "latency_ms"])[["success", "time_to_target_s", "r"]].mean()
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.2))
    w = 0.38
    for i, k in enumerate(("ridge", "gru")):
        x = np.array(SUBJECTS) + (i - 0.5) * w
        g = now[now.hand == k].set_index("subject").reindex(SUBJECTS)
        axs[0].bar(x, g.success * 100, w * 0.95, color=COLORS[k], label=LABELS[k])
        axs[0].scatter(
            x,
            g.chance * 100,
            marker="_",
            s=200,
            color="k",
            zorder=3,
            label="chance" if i == 0 else None,
        )
    axs[0].axhline(100, color="0.5", ls="--", lw=0.8)
    axs[0].set_xticks(SUBJECTS, [f"sub{s}" for s in SUBJECTS])
    axs[0].set_ylabel("trials completed (%)")
    axs[0].set_title("success (true hand = 100 %)", fontsize=9)
    axs[0].set_ylim(0, 125)
    axs[0].legend(fontsize=7, loc="upper left", ncol=3)
    for k in ("true", "ridge", "gru"):
        g = lat.loc[k]
        axs[1].plot(g.index, g.time_to_target_s, "o-", color=COLORS[k], ms=4, label=LABELS[k])
        if k != "true":
            axs[2].plot(g.index, g.r, "o-", color=COLORS[k], ms=4, label=LABELS[k])
    axs[1].set_ylabel("median time to target (s)")
    axs[1].set_title("time to target", fontsize=9)
    axs[2].set_ylabel("test r")
    axs[2].set_title("decoded vs true finger position", fontsize=9)
    for ax in axs[1:]:
        ax.set_xlabel("added latency (ms)")
        ax.legend(fontsize=7)
    plt.tight_layout()
    return fig


def plot_system(med, actuator_ms, success):
    """Processing stages and measured median times per 40-ms bin."""
    blocks = [
        ("ECoG", f"{ev.FS} Hz; one 40-sample\nchunk per bin"),
        (
            "Signal processing",
            f"causal filters, median ref.,\n8 high-gamma bands\n{med.features:.2f} ms",
        ),
        ("Decoder", f"ridge, 13 bins: {med.ridge:.2f} ms\nGRU, 100 bins: {med.gru:.2f} ms"),
        ("Actuator", f"gain, smoothing\n(τ = 0.1 s), joint angles\n{actuator_ms:.3f} ms"),
        (
            "Virtual hand",
            f"finger-selection task\nridge {success['ridge']:.0%}, GRU {success['gru']:.0%}\n(true hand 100 %)",
        ),
    ]
    w, h, gap = 1.75, 1.0, 0.4
    fig, ax = plt.subplots(figsize=(11, 2.8))
    for i, (title, sub) in enumerate(blocks):
        x = i * (w + gap)
        ax.add_patch(plt.Rectangle((x, 0), w, h, fc="0.95", ec="0.35"))
        ax.text(x + w / 2, 0.8, title, ha="center", va="center", fontsize=9, weight="bold")
        ax.text(x + w / 2, 0.38, sub, ha="center", va="center", fontsize=7.5)
        if i:
            ax.annotate(
                "", (x, h / 2), (x - gap, h / 2), arrowprops=dict(arrowstyle="->", color="0.35")
            )
    x_end = len(blocks) * (w + gap) - gap
    ax.annotate(
        "",
        (w / 2, h),
        (x_end - w / 2, h),
        arrowprops=dict(arrowstyle="->", ls="--", color="0.5", connectionstyle="arc3,rad=0.15"),
    )
    ax.text(
        x_end / 2,
        h + 0.62,
        "visual feedback to the user (absent here: the recording is open loop)",
        ha="center",
        fontsize=8,
        color="0.35",
    )
    ax.text(
        x_end / 2,
        -0.22,
        f"whole loop per 40-ms bin (median): {med['GRU loop']:.1f} ms with the GRU, "
        f"{med['ridge loop']:.2f} ms with ridge",
        ha="center",
        va="top",
        fontsize=8,
    )
    ax.set_xlim(-0.1, x_end + 0.1)
    ax.set_ylim(-0.5, 1.85)
    ax.axis("off")
    return fig
