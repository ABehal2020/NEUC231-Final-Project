"""Filter group delay and decoder output lag."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, iirnotch, sosfreqz, tf2sos

from .. import evaluation as ev

HP_HZ, LINE, NOTCH_Q = 0.15, (60, 120, 180), 30
CLEAN_SOS = np.vstack(
    [butter(4, HP_HZ, btype="high", fs=ev.FS, output="sos")]
    + [tf2sos(*iirnotch(f0, NOTCH_Q, fs=ev.FS)) for f0 in LINE]
)  # high-pass + notches, as in 07


def band_edges(n_bands):
    """n_bands log-spaced high-gamma bands from 70 to 150 Hz (01 uses 8)."""
    e = np.geomspace(70, 150, n_bands + 1)
    return list(zip(e[:-1], e[1:]))


def chain_delay(n_bands=8, order=4):
    """Delay of 01's causal chain in each high-gamma band, in ms.

    1. Frequency response of high-pass + notches + the band's band-pass, from 1 to 300 Hz.
    2. Group delay τ(f) = −dφ/dω.
    3. Average τ(f) over the band, weighted by the chain's power gain (what reaches the band's envelope).
    Returns a list with one value per band."""
    f = np.linspace(1, 300, 30000)
    out = []
    for lo, hi in band_edges(n_bands):
        bp = butter(order, [lo, hi], btype="band", fs=ev.FS, output="sos")
        _, h = sosfreqz(np.vstack([CLEAN_SOS, bp]), worN=f, fs=ev.FS)
        tau = -np.gradient(np.unwrap(np.angle(h)), 2 * np.pi * f)
        w = np.abs(h) ** 2 * ((f >= lo) & (f <= hi))
        out.append(1000 * np.sum(tau * w) / np.sum(w))
    return out


DESIGNS = {
    "8 bands, order 4 (01)": (8, 4),
    "8 bands, order 2": (8, 2),
    "4 bands, order 4": (4, 4),
    "2 bands, order 4": (2, 4),
    "1 band, order 4": (1, 4),
}


def plot_latency(lag, tab):
    """Filter delay, lag versus accuracy, and the cost of each causal filter-bank design."""
    DESIGN_COLORS = dict(zip(DESIGNS, ["k", "C2", "C4", "C5", "C7"]))
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))

    # (a) delay of each band's envelope, per filter bank
    for name, (n, order) in DESIGNS.items():
        centres = [np.sqrt(lo * hi) for lo, hi in band_edges(n)]
        ax[0].plot(
            centres, chain_delay(n, order), "o-", c=DESIGN_COLORS[name], ms=4, lw=1.5, label=name
        )
    ax[0].set(
        xlabel="band centre (Hz)",
        ylabel="delay of the band envelope (ms)",
        ylim=(0, None),
        title="(a) Causal filter delay by band",
    )
    ax[0].legend(fontsize=8, frameon=False)

    # (b) matching zero-phase and causal runs from 02 and 03
    m = lag.groupby(["decoder", "features"])[["r", "lag_ms"]].mean()
    for dec, c, lab in (
        ("ols", "0.6", "least squares"),
        ("kalman", "0.35", "Kalman"),
        ("ridge", "C0", "ridge"),
        ("gru", "C1", "GRU"),
    ):
        zp, ca = m.loc[(dec, "HG")], m.loc[(dec, "HG-causal")]
        ax[1].annotate(
            "",
            xy=(ca.lag_ms, ca.r),
            xytext=(zp.lag_ms, zp.r),
            arrowprops=dict(arrowstyle="->", color=c, lw=1.5),
        )
        ax[1].plot(zp.lag_ms, zp.r, "o", c=c, ms=8)
        ax[1].plot(ca.lag_ms, ca.r, "o", mfc="white", mec=c, mew=2, ms=8)
        ax[1].annotate(
            lab,
            (zp.lag_ms, zp.r),
            xytext=(-8, 6),
            textcoords="offset points",
            ha="right",
            fontsize=8.5,
            color=c,
        )
    ax[1].plot([], [], "o", c="0.4", ms=7, label="HG (zero-phase)")
    ax[1].plot([], [], "o", mfc="white", mec="0.4", mew=2, ms=7, label="HG-causal")
    ax[1].set(
        xlim=(0, 125),
        xlabel="output lag (ms; how late the prediction is)",
        ylabel="test r (mean of 3 subjects)",
        title="(b) Zero-phase → causal (02, 03)",
    )
    ax[1].legend(fontsize=8, frameon=False, loc="upper right")

    # (c) ridge refitted on each causal filter bank
    zp = m.loc[("ridge", "HG")]
    ax[2].plot(zp.lag_ms, zp.r, "o", c="C0", ms=8, label="ridge · HG (zero-phase)")
    for name, row in tab.iterrows():
        ax[2].plot(
            row.lag_ms,
            row.r,
            "s",
            mfc="white",
            mec=DESIGN_COLORS[name],
            mew=2,
            ms=8,
            label=f"ridge · causal, {name}",
        )
    ax[2].set(xlabel="output lag (ms)", title="(c) Ridge on each causal filter bank")
    ax[2].legend(fontsize=7.5, frameon=False, loc="lower left")
    for a_ in ax:
        a_.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig
