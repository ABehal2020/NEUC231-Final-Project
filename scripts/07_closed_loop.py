"""Replay each test recording in 40-ms chunks. Compare the two causal decoders under the same hand calibration, actuator dynamics and finger-selection rule."""

import sys
import time
from collections import deque
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, iirnotch, sosfilt, tf2sos

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from finger_flexion import evaluation as ev  # split, metrics, chance level, run log (see 00)
from finger_flexion import linear as lin  # ridge decoder (02)
from finger_flexion import networks as nw  # NetDecoder (03)

NB = "07_closed_loop"  # ev.log_run writes to outputs/runs/<NB>.csv
MODEL_DIR = ev.RESULTS_DIR / "models"
TABLE_DIR = ev.RESULTS_DIR / "tables"
SUBJECTS = (1, 2, 3)
FEATURES = "HG-causal"  # the only input that is causal end to end (02, 03)
CPU = torch.device("cpu")  # one window at a time is too small to gain from the GPU
torch.set_num_threads(4)

# 01's causal path, same constants as 01
HP_HZ, LINE, NOTCH_Q = 0.15, (60, 120, 180), 30
HG_EDGES = np.geomspace(70, 150, 9)

COLORS = {"true": "k", "ridge": "C0", "gru": "C1"}
LABELS = {"true": "true hand (glove)", "ridge": "ridge (02)", "gru": "GRU (03)"}

runs02 = ev.load_runs().query(
    'notebook == "02_linear_decoders" and features == @FEATURES '
    'and decoder == "ridge" and split == "test"'
)
ALPHA = {s: float(n.split("=")[1]) for s, n in zip(runs02.subject, runs02.notes)}
print("ridge penalty chosen on validation in 02:", ALPHA)

# Streaming signal processing


class StreamingFeatures:
    """01's causal high-gamma path, one 40-ms chunk at a time.

    1. Design 01's causal filters as second-order sections: the 0.15-Hz high-pass and the 60/120/180-Hz notches
       in one cascade, and one 4th-order band-pass per high-gamma sub-band.
    2. Keep every filter's state between calls, starting from zero as 01's batch filters do.
    3. band_power(chunk): keep the good electrodes → high-pass and notches → median reference → band-pass →
       log of the mean square. Returns (electrodes, 8).
    4. step(chunk): z-score each band with the calibration statistics and average the 8 bands. Returns one
       value per electrode: the HG-causal feature row."""

    def __init__(self, bad, n_channels, band_scaler=None):
        self.good = np.setdiff1d(np.arange(n_channels), bad)
        n = len(self.good)
        self.clean = np.vstack(
            [butter(4, HP_HZ, btype="high", fs=ev.FS, output="sos")]
            + [tf2sos(*iirnotch(f0, NOTCH_Q, fs=ev.FS)) for f0 in LINE]
        )
        self.bands = [
            butter(4, [lo, hi], btype="band", fs=ev.FS, output="sos")
            for lo, hi in zip(HG_EDGES[:-1], HG_EDGES[1:])
        ]
        self.z_clean = np.zeros((len(self.clean), 2, n))
        self.z_bands = [np.zeros((len(sos), 2, n)) for sos in self.bands]
        self.band_scaler = band_scaler

    def band_power(self, chunk):
        x, self.z_clean = sosfilt(self.clean, chunk[:, self.good], axis=0, zi=self.z_clean)
        x = x - np.median(x, axis=1, keepdims=True)  # common median reference
        out = np.empty((len(self.good), len(self.bands)))
        for k, sos in enumerate(self.bands):
            y, self.z_bands[k] = sosfilt(sos, x, axis=0, zi=self.z_bands[k])
            out[:, k] = np.log(np.mean(y**2, axis=0))
        return out

    def step(self, chunk):
        B = self.band_power(chunk)
        return ((B - self.band_scaler.m) / self.band_scaler.s).mean(axis=1)


def chunks(X):
    """The recording as consecutive 40-sample chunks (a trailing partial bin is dropped, as in 01)."""
    for t in range(X.shape[0] // ev.BIN):
        yield X[t * ev.BIN : (t + 1) * ev.BIN]


SCALERS, rows = {}, []
for s in SUBJECTS:
    X_train, _, _ = ev.load_subject(s)
    F = ev.load_features(s, "binned")
    t0 = time.time()
    cal = StreamingFeatures(F["bad"], X_train.shape[1])
    B = np.stack([cal.band_power(c) for c in chunks(X_train)])  # (bins, electrodes, 8)
    SCALERS[s] = ev.TrainScaler(outlier_z=None).fit(B)  # the statistics 01's hg_combine uses
    H = ((B - SCALERS[s].m) / SCALERS[s].s).mean(-1)
    rows.append(
        dict(
            subject=s,
            electrodes=B.shape[1],
            bins=B.shape[0],
            seconds=round(time.time() - t0, 1),
            max_abs_diff_vs_01=np.abs(H - F["hg_causal_train"]).max(),
        )
    )
del X_train, F, B, H

# Decoder in the loop


class RidgeStep:
    """02's ridge decoder, one bin at a time.

    1. Z-score the new feature row with the decoder's training scaler.
    2. Put it at the front of a buffer of the last `history` rows (lag 0 first, the order of its weights).
    3. Return (buffer − mean) · w + mean finger position. As in 02, the first `history` bins get NaN."""

    def __init__(self, dec, alpha):
        self.dec, self.w, self.n = dec, dec.w[alpha], 0
        self.buffer = deque(maxlen=dec.history)

    def step(self, row):
        self.buffer.appendleft(self.dec.scalers[0].transform(row[None])[0])
        self.n += 1
        if self.n <= self.dec.history:
            return np.full(5, np.nan)
        return (np.concatenate(self.buffer) - self.dec.z_mean) @ self.w + self.dec.y_mean


class NetStep:
    """03's network, one bin at a time.

    1. Append the new feature row to a buffer of the last `window` rows.
    2. Once the buffer is full: z-score it with the network's training scaler, run the network on that one
       window and convert the output back to glove units. Before that, NaN (as in 03)."""

    def __init__(self, dec):
        self.dec = dec
        self.buffer = deque(maxlen=dec.cfg["window"])
        dec.model.eval()

    @torch.no_grad()
    def step(self, row):
        self.buffer.append(row)
        if len(self.buffer) < self.buffer.maxlen:
            return np.full(5, np.nan)
        x = torch.from_numpy(self.dec.xs.transform(np.stack(self.buffer)))[
            None
        ]  # (1, window, electrodes)
        return self.dec.model(x)[0].numpy() * self.dec.y_s + self.dec.y_m


def stream(X, features, decoders):
    """Run a whole recording bin by bin.

    1. For each 40-sample chunk: features.step → one feature row; then each decoder's step → 5 finger positions.
    2. Time each stage at every step.
    Returns ({decoder: predictions (bins, 5)}, feature rows (bins, electrodes), ms per bin with one column per stage)."""
    T = X.shape[0] // ev.BIN
    P = {k: np.full((T, 5), np.nan) for k in decoders}
    H = np.empty((T, len(features.good)))
    ms = np.empty((T, 1 + len(decoders)))
    for t, chunk in enumerate(chunks(X)):
        t0 = time.perf_counter()
        H[t] = features.step(chunk)
        ms[t, 0] = (time.perf_counter() - t0) * 1e3
        for j, (k, dec) in enumerate(decoders.items(), start=1):
            t0 = time.perf_counter()
            P[k][t] = dec.step(H[t])
            ms[t, j] = (time.perf_counter() - t0) * 1e3
    return P, H, pd.DataFrame(ms, columns=["features", *decoders])


STREAM, timing, checks = {}, [], []
for s in SUBJECTS:
    _, _, X_test = ev.load_subject(s)
    F = ev.load_features(s, "binned")
    Y = ev.targets(s, "train")
    ridge = lin.RidgeDecoder(alphas=(ALPHA[s],)).fit(
        [F["hg_causal_train"]], Y, np.arange(len(Y))
    )  # 02's final ridge
    gru = nw.NetDecoder.load(
        MODEL_DIR / f"final_sub{s}_{FEATURES}_gru_seed0.pt", device=CPU
    )  # 03's GRU
    P, H, ms = stream(
        X_test,
        StreamingFeatures(F["bad"], X_test.shape[1], SCALERS[s]),
        {"ridge": RidgeStep(ridge, ALPHA[s]), "gru": NetStep(gru)},
    )
    STREAM[s] = dict(P=P, ridge=ridge, gru=gru, hg_train=F["hg_causal_train"])
    checks.append(
        dict(subject=s, stage="features", max_abs_diff=np.abs(H - F["hg_causal_test"]).max())
    )
    for k, dec in (("ridge", ridge), ("gru", gru)):
        logged = ev.load_prediction(ev.run_id(s, FEATURES, k, "test"))["y_pred"]
        ok = np.isfinite(logged).all(1)
        loop = ms["features"] + ms[k]
        row = ev.log_run(
            s,
            FEATURES,
            f"{k}-stream",
            "test",
            P[k],
            notebook=NB,
            causal=True,
            n_params=dec.n_params,
            ms_per_bin=round(float(loop.median()), 3),
            notes=f"streamed bin by bin; 99th pct {loop.quantile(0.99):.2f} ms, max {loop.max():.2f} ms",
        )
        checks.append(
            dict(
                subject=s,
                stage=k,
                max_abs_diff=np.abs(P[k][ok] - logged[ok]).max(),
                same_missing_bins=bool((np.isnan(P[k]).any(1) == ~ok).all()),
                r_streamed=row["r"],
                r_logged=ev.score(ev.targets(s, "test"), logged)["r"],
            )
        )
    timing.append(ms.assign(subject=s))
del X_test, F
timing = pd.concat(timing, ignore_index=True)

timing["ridge loop"] = timing.features + timing.ridge
timing["GRU loop"] = timing.features + timing.gru
stages = timing.drop(columns="subject")
tt = pd.DataFrame(
    {"median ms": stages.median(), "99th pct ms": stages.quantile(0.99), "max ms": stages.max()}
)
BUDGET_MS = 1000 * ev.BIN / ev.FS
tt["median share of budget"] = (tt["median ms"] / BUDGET_MS).map("{:.1%}".format)
tt["steps over 40 ms"] = (stages > BUDGET_MS).sum()
print(f"{len(stages)} steps in all (3 subjects)")

# Actuator: a virtual hand

TAU = 0.1  # s, smoothing time constant


class Actuator:
    """Decoded finger positions → flexion levels for the virtual hand, one bin at a time.

    1. calibrate(P_train): each finger's rest level (median) and full flexion (99th percentile) of the signal that
       drives this hand, on the training recording.
    2. step(p): flexion e = (p − rest) / (full − rest); one-pole low-pass e_s ← e_s + a (e − e_s) with
       a = 1 − exp(−40 ms / τ); floored at 0 (the glove's rest is near its lowest value). A bin without a
       prediction (NaN) counts as rest.
    3. run(P): step through a whole recording. Returns the smoothed flexion levels (bins, 5); 1 = full flexion."""

    def __init__(self, tau=TAU):
        self.a = 1 - np.exp(-ev.BIN / ev.FS / tau) if tau else 1.0

    def calibrate(self, P_train):
        self.rest, self.full = np.nanmedian(P_train, 0), np.nanpercentile(P_train, 99, 0)
        return self

    def step(self, p):
        e = np.nan_to_num((p - self.rest) / (self.full - self.rest))
        self.e = self.e + self.a * (e - self.e)
        return np.maximum(self.e, 0)

    def run(self, P):
        self.e = np.zeros(5)
        return np.stack([self.step(p) for p in P])


def drive(s, tau=TAU):
    """Flexion levels of the true hand and each decoded hand on subject s's test recording."""
    d = STREAM[s]
    train = {
        "true": ev.targets(s, "train"),
        "ridge": d["ridge"].predict([d["hg_train"]]),
        "gru": d["gru"].predict(d["hg_train"]),
    }
    test = {"true": ev.targets(s, "test"), **d["P"]}
    return {k: Actuator(tau).calibrate(train[k]).run(test[k]) for k in train}


E, smooth = {}, []
for s in SUBJECTS:
    for tau in (0, 0.05, TAU, 0.2):
        Es = drive(s, tau)
        if tau == TAU:
            E[s] = Es
        for k, e in Es.items():
            jitter = np.abs(np.diff(e[:, list(ev.SCORED)], axis=0)).mean()
            smooth.append(
                dict(
                    subject=s,
                    tau_s=tau,
                    hand=k,
                    r=ev.score(ev.targets(s, "test"), e)["r"] if k != "true" else np.nan,
                    jitter=jitter,
                )
            )
smooth = pd.DataFrame(smooth)
t0 = time.perf_counter()
Actuator().calibrate(ev.targets(1, "train")).run(STREAM[1]["P"]["gru"])
ACT_MS = (time.perf_counter() - t0) * 1e3 / len(STREAM[1]["P"]["gru"])
print(f"actuator: {ACT_MS:.3f} ms per bin")

# Select the median-performing subject and the ten seconds with the most active fingers.
r_gru = {s: ev.score(ev.targets(s, "test"), STREAM[s]["P"]["gru"])["r"] for s in SUBJECTS}
FIG_SUB = sorted(SUBJECTS, key=r_gru.get)[1]
Et = E[FIG_SUB]["true"][:, list(ev.SCORED)]
L = 10 * ev.FS // ev.BIN
starts = np.arange(0, len(Et) - L, 25)
START = max(starts, key=lambda a: ((Et[a : a + L].max(0) > 0.5).sum(), Et[a : a + L].std(0).sum()))

t = np.arange(START, START + L)
window = pd.concat(
    [
        pd.DataFrame(signal[t], columns=ev.FINGERS).assign(subject=FIG_SUB, bin=t, hand=k)
        for k, signal in E[FIG_SUB].items()
    ]
)

from finger_flexion.figures.hand import plot_hand

TABLE_DIR.mkdir(parents=True, exist_ok=True)
window.to_csv(TABLE_DIR / "07_hand_window.csv", index=False)
bench = stages.agg(["median", "max"]).T.rename(columns={"median": "median_ms", "max": "max_ms"})
bench["p99_ms"] = stages.quantile(0.99)
bench.loc["actuator", "median_ms"] = ACT_MS
bench.rename_axis("stage").to_csv(TABLE_DIR / "07_timing.csv")
fig = plot_hand(window)
ev.FIG_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(ev.FIG_DIR / "07_closed_loop.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# Feedback task

THR, DWELL, MERGE, MIN_LEN, PURITY, POST = 0.3, 12, 13, 5, 0.8, 25  # flexion level; then bins
TARGETS = list(ev.SCORED)


def find_trials(E):
    """Movement trials in the true hand's flexion levels E (bins, 5).

    1. A bin is active when any finger's flexion passes THR. Active stretches less than MERGE bins apart are merged,
       and stretches shorter than MIN_LEN bins are dropped.
    2. A stretch's finger is the one most often most flexed while active; its purity is that share.
    3. Keep the scored fingers with purity ≥ PURITY.
    Returns a DataFrame with on, off (bins) and finger."""
    active, lead, T = (E > THR).any(1), E.argmax(1), len(E)
    out, t = [], 0
    while t < T:
        if not active[t]:
            t += 1
            continue
        u = t
        while u < T and active[u : u + MERGE].any():
            u += 1
        if u - t >= MIN_LEN:
            led = lead[t:u][active[t:u]]
            f = np.bincount(led, minlength=5).argmax()
            out.append(dict(on=t, off=u, finger=f, purity=(led == f).mean()))
        t = u
    d = pd.DataFrame(out)
    return d[d.finger.isin(TARGETS) & (d.purity >= PURITY)].reset_index(drop=True)


def select(E, on, off):
    """The hand's first selection within one trial: (finger, bin), or (None, None) for a miss."""
    prev, count = None, 0
    for t in range(on, min(off + POST, len(E))):
        k = TARGETS[int(np.argmax(E[t, TARGETS]))]
        if E[t, k] > THR:
            count = count + 1 if k == prev else 1
            prev = k
            if count >= DWELL:
                return k, t
        else:
            prev, count = None, 0
    return None, None


def run_task(E, trials, delay=0):
    """Play one hand through every trial, with `delay` extra bins between the decoder and the hand.
    Returns one row per trial: outcome ('success', 'wrong' or 'miss') and time to target in s."""
    if delay:
        E = np.vstack([np.zeros((delay, 5)), E[:-delay]])
    rows = []
    for tr in trials.itertuples():
        f, t = select(E, tr.on, tr.off)
        outcome = "miss" if f is None else "success" if f == tr.finger else "wrong"
        rows.append(
            dict(
                finger=tr.finger,
                outcome=outcome,
                time_s=(t - tr.on) * ev.BIN / ev.FS if outcome == "success" else np.nan,
            )
        )
    return pd.DataFrame(rows)


LAGS = range(6)  # extra delay in bins: 0–200 ms
rng = np.random.default_rng(0)
TRIALS, rows = {}, []
for s in SUBJECTS:
    found = find_trials(E[s]["true"])
    TRIALS[s] = found[(run_task(E[s]["true"], found).outcome == "success").to_numpy()].reset_index(
        drop=True
    )
    y = ev.targets(s, "test")
    for k in ("true", "ridge", "gru"):
        for lag in LAGS:
            res = run_task(E[s][k], TRIALS[s], lag)
            share = res.outcome.value_counts(normalize=True).reindex(
                ["success", "wrong", "miss"], fill_value=0
            )
            row = dict(
                subject=s,
                hand=k,
                latency_ms=lag * 40,
                trials=len(res),
                movements_found=len(found),
                **share.to_dict(),
                time_to_target_s=res.time_s.median(),
            )
            if k != "true":
                P = STREAM[s]["P"][k]
                row["r"] = ev.score(y, np.vstack([np.full((lag, 5), np.nan), P[: len(P) - lag]]))[
                    "r"
                ]
                if lag == 0:
                    shifts = rng.integers(10 * 25, len(P) - 10 * 25, 20)
                    row["chance"] = np.mean(
                        [
                            (
                                run_task(np.roll(E[s][k], int(sh), 0), TRIALS[s]).outcome
                                == "success"
                            ).mean()
                            for sh in shifts
                        ]
                    )
            rows.append(row)
task = pd.DataFrame(rows)
TABLE_DIR.mkdir(parents=True, exist_ok=True)
task.to_csv(TABLE_DIR / "07_task.csv", index=False)

now = task[task.latency_ms == 0]
summary = now.groupby("hand", sort=False)[
    ["movements_found", "trials", "success", "wrong", "miss", "chance", "time_to_target_s"]
].mean()
summary.loc[:, "success per subject"] = now.groupby("hand", sort=False).success.apply(
    lambda x: " / ".join(f"{v:.0%}" for v in x)
)

SUCC = summary.success.to_dict()
from finger_flexion.figures.hand import plot_task

fig = plot_task(task)
ev.FIG_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(ev.FIG_DIR / "07_task.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# System diagram

from finger_flexion.figures.hand import plot_system

fig = plot_system(timing.drop(columns="subject").median(), ACT_MS, SUCC)
ev.FIG_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(ev.FIG_DIR / "07_system.png", dpi=150, bbox_inches="tight")
plt.close(fig)
