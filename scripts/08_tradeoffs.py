"""Measure the cost of causal filtering, temporal history and real-time inference. Test how decoder accuracy changes after electrode loss and added broadband noise."""

import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, filtfilt, hilbert, iirnotch, sosfilt, sosfiltfilt, welch
from torch.utils.flop_counter import FlopCounterMode

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from finger_flexion import evaluation as ev  # split, metrics, chance level, run log (see 00)
from finger_flexion import linear as lin  # feature sets + ridge decoder (02)
from finger_flexion import networks as nw  # inputs + NetDecoder (03)

NB = "08_tradeoffs"  # ev.log_run writes to outputs/runs/<NB>.csv
MODEL_DIR = ev.RESULTS_DIR / "models"
TABLE_DIR = ev.RESULTS_DIR / "tables"
SUBJECTS = (1, 2, 3)
BIN_MS = 1000 * ev.BIN / ev.FS  # 40 ms: one bin, and the time a real-time decoder has for each step
CPU = torch.device("cpu")  # one window at a time, as in 07
torch.set_num_threads(4)

# 01's filters (same constants as 01 and 07)
HP_HZ, LINE, NOTCH_Q = 0.15, (60, 120, 180), 30
HG_EDGES = np.geomspace(70, 150, 9)

runs = ev.load_runs().query('split == "test"')
ridge02 = runs.query('notebook == "02_linear_decoders" and decoder == "ridge"')
ALPHA = {
    (r.subject, r.features): float(r.notes.split("=")[1]) for r in ridge02.itertuples()
}  # 02's penalties
Y_TEST = {s: ev.targets(s, "test") for s in SUBJECTS}


def output_lag(y_true, y_pred, lags=np.arange(-10, 16)):
    """How late a decoder's output is: the shift that best lines it up with the glove.

    1. Shift the prediction against the true trace by L bins, L = −10 … +15 (+ = the prediction trails).
    2. At each shift, correlate prediction and glove for each scored finger and average the r.
    3. Take the best shift and refine it between bins with a parabola through its two neighbours.
    Returns (lag in ms, r at that lag)."""
    ok = np.isfinite(y_pred).all(1)
    y, p = y_true[ok], y_pred[ok]
    T, r = len(y), []
    for L in lags:
        a, b = (y[: T - L], p[L:]) if L >= 0 else (y[-L:], p[: T + L])
        r.append(np.mean([np.corrcoef(a[:, j], b[:, j])[0, 1] for j in ev.SCORED]))
    r = np.array(r)
    i = int(np.argmax(r))
    d = (
        0.5 * (r[i - 1] - r[i + 1]) / (r[i - 1] - 2 * r[i] + r[i + 1])
        if 0 < i < len(r) - 1
        else 0.0
    )
    return float((lags[i] + d) * BIN_MS), float(r[i])


def fit_ridge(train, test, Y, history=ev.HISTORY):
    """02's recipe for one ridge decoder.

    1. Fit every penalty in lin.ALPHAS on the fit rows; keep the one with the best validation R².
    2. Refit that penalty on all training rows and predict the test recording.
    Returns (decoder, alpha, validation r, test prediction, refit seconds)."""
    fit, val = ev.train_val_split(len(Y))
    dec = lin.RidgeDecoder(history=history).fit(train, Y, fit)
    scores = {a: ev.score(Y[val], dec.predict(train, a)[val]) for a in dec.alphas}
    alpha = max(scores, key=lambda a: scores[a]["r2"])
    t0 = time.time()
    final = lin.RidgeDecoder(alphas=(alpha,), history=history).fit(train, Y, np.arange(len(Y)))
    return final, alpha, scores[alpha]["r"], final.predict(test), time.time() - t0


from finger_flexion.figures.latency import CLEAN_SOS, band_edges


def clean_causal(X, bad):
    """01's causal cleaning: 0.15-Hz high-pass and 60/120/180-Hz notches run forward only, then the common median
    reference over the good electrodes. Returns (samples, good electrodes)."""
    good = np.setdiff1d(np.arange(X.shape[1]), bad)
    x = sosfilt(CLEAN_SOS, X, axis=0)[:, good]
    return x - np.median(x, 1, keepdims=True)


def hg_causal_bands(x, n_bands=8, order=4):
    """01's causal high-gamma power, with the filter bank as a parameter.

    1. Band-pass the cleaned signal into n_bands bands (Butterworth of the given order, forward only).
    2. Square, average in 40-ms bins and take the log.
    01 uses 8 bands of order 4. Returns (bins, electrodes, n_bands)."""
    return np.stack(
        [
            np.log(
                ev.binmean(
                    sosfilt(butter(order, band, btype="band", fs=ev.FS, output="sos"), x, axis=0)
                    ** 2
                )
            )
            for band in band_edges(n_bands)
        ],
        -1,
    )


def clean_zero_phase(X, bad):
    """01's default cleaning: the same high-pass and notches run forward and backward, then the median reference."""
    good = np.setdiff1d(np.arange(X.shape[1]), bad)
    x = sosfiltfilt(butter(4, HP_HZ, btype="high", fs=ev.FS, output="sos"), X, axis=0)
    for f0 in LINE:
        b, a = iirnotch(f0, NOTCH_Q, fs=ev.FS)
        x = filtfilt(b, a, x, axis=0)
    x = x[:, good]
    return x - np.median(x, 1, keepdims=True)


def hg_zero_phase_bands(x):
    """01's default high-gamma power: zero-phase band-pass, Hilbert envelope squared, bin mean, log."""
    return np.stack(
        [
            np.log(
                ev.binmean(
                    np.abs(
                        hilbert(
                            sosfiltfilt(
                                butter(4, band, btype="band", fs=ev.FS, output="sos"), x, axis=0
                            ),
                            axis=0,
                        )
                    )
                    ** 2
                )
            )
            for band in band_edges(8)
        ],
        -1,
    )


def combine_bands(B, scaler):
    """01's last step: z-score each band with training statistics and average the bands → (bins, electrodes)."""
    return scaler.transform(B).mean(-1)


RAW = {}
for s in SUBJECTS:
    X_train, _, X_test = ev.load_subject(s)
    F = ev.load_features(s, "binned")
    RAW[s] = dict(X_train=X_train, X_test=X_test, bad=F["bad"], F=F)

# check on subject 1's test recording
d = RAW[1]
B_tr = hg_causal_bands(clean_causal(d["X_train"], d["bad"]))
sc = ev.TrainScaler(outlier_z=None).fit(B_tr)
hc = combine_bands(hg_causal_bands(clean_causal(d["X_test"], d["bad"])), sc)
x0 = clean_zero_phase(d["X_test"], d["bad"])
pd.Series(
    {
        "HG-causal": np.abs(hc - d["F"]["hg_causal_test"]).max(),
        "LMP": np.abs(ev.binmean(x0).astype(np.float32) - d["F"]["lmp_test"]).max(),
    },  # 01 saves float32
    name="max |rebuilt − 01| (sub1 test)",
)

# Latency

from finger_flexion.figures.latency import chain_delay

a = 1 - np.exp(-BIN_MS / 1000 / 0.1)  # 07's actuator: one-pole low-pass, τ = 0.1 s
t07 = runs.query('notebook == "07_closed_loop"').groupby("decoder").ms_per_bin.median()
hg01 = chain_delay(8, 4)
budget = pd.DataFrame(
    [
        (
            "waiting for the bin",
            "a bin is decoded at its end, 20 ms after its centre",
            BIN_MS / 2,
            BIN_MS / 2,
        ),
        (
            "HG-causal filters (01)",
            f"mean over 8 bands ({min(hg01):.0f}–{max(hg01):.0f} ms)",
            np.mean(hg01),
            np.mean(hg01),
        ),
        ("features + decoder (07)", "median measured step", t07["ridge-stream"], t07["gru-stream"]),
        (
            "actuator smoothing (07)",
            "one-pole low-pass, τ = 0.1 s: (1 − a)/a bins",
            (1 - a) / a * BIN_MS,
            (1 - a) / a * BIN_MS,
        ),
    ],
    columns=["stage", "how", "ridge (ms)", "GRU (ms)"],
).set_index("stage")
budget.loc["total"] = ["", budget["ridge (ms)"].sum(), budget["GRU (ms)"].sum()]

LAG = []
for r in runs.itertuples():
    if r.notebook in ("02_linear_decoders", "03_neural_decoders") and r.features in (
        "HG",
        "HG-causal",
        "LMP+HG",
    ):
        lag, _ = output_lag(Y_TEST[r.subject], ev.load_prediction(r.run_id)["y_pred"])
        LAG.append(
            dict(
                subject=r.subject,
                features=r.features,
                decoder=r.decoder,
                causal=r.causal,
                r=r.r,
                lag_ms=lag,
            )
        )
LAG = pd.DataFrame(LAG)

pairs = (
    LAG[
        LAG.features.isin(["HG", "HG-causal"]) & LAG.decoder.isin(["ols", "ridge", "kalman", "gru"])
    ]
    .groupby(["decoder", "features"])[["r", "lag_ms"]]
    .mean()
    .unstack("features")
)
pairs.columns = [f"{m} · {f}" for m, f in pairs.columns]
pairs["r lost"] = pairs["r · HG"] - pairs["r · HG-causal"]
pairs["lag added (ms)"] = pairs["lag_ms · HG-causal"] - pairs["lag_ms · HG"]

from finger_flexion.figures.latency import DESIGNS

rows = []
for s in SUBJECTS:
    d = RAW[s]
    Y = ev.targets(s, "train")
    x_tr, x_te = clean_causal(d["X_train"], d["bad"]), clean_causal(d["X_test"], d["bad"])
    for name, (n, order) in DESIGNS.items():
        t0 = time.time()
        B_tr = hg_causal_bands(x_tr, n, order)
        sc = ev.TrainScaler(outlier_z=None).fit(B_tr)
        H_tr, H_te = combine_bands(B_tr, sc), combine_bands(hg_causal_bands(x_te, n, order), sc)
        feat_s = (
            (time.time() - t0) / (len(B_tr) + len(H_te)) * 1000
        )  # batch ms per bin, both recordings
        dec, alpha, val_r, P, fit_s = fit_ridge([H_tr], [H_te], Y)
        if (n, order) == (8, 4):  # 01's bank = 02's HG-causal run
            r = ev.score(Y_TEST[s], P)["r"]
        else:
            r = ev.log_run(
                s,
                f"HG-causal-{n}x{order}",
                "ridge",
                "test",
                P,
                notebook=NB,
                causal=True,
                n_params=dec.n_params,
                fit_s=fit_s,
                notes=f"alpha={alpha:g}; {name}",
            )["r"]
        rows.append(
            dict(
                subject=s,
                design=name,
                alpha=alpha,
                val_r=val_r,
                r=r,
                lag_ms=output_lag(Y_TEST[s], P)[0],
                feature_ms_per_bin=feat_s,
            )
        )
    del x_tr, x_te
designs = pd.DataFrame(rows)

tab = designs.groupby("design", sort=False)[["val_r", "r", "lag_ms", "feature_ms_per_bin"]].mean()
tab.insert(0, "filter delay (ms)", [np.mean(chain_delay(n, o)) for n, o in DESIGNS.values()])
tab.insert(1, "filter sections per electrode", [n * o for n, o in DESIGNS.values()])
tab.to_csv(TABLE_DIR / "08_filter_banks.csv")
print(
    "02 logged HG-causal ridge r:",
    round(
        runs.query(
            'decoder == "ridge" and features == "HG-causal" and notebook == "02_linear_decoders"'
        ).r.mean(),
        3,
    ),
)

from finger_flexion.figures.latency import plot_latency

LAG.to_csv(TABLE_DIR / "08_lag.csv", index=False)
fig = plot_latency(LAG, tab)
ev.FIG_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(ev.FIG_DIR / "08_latency.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# History length

HISTORIES = (1, 2, 4, 7, 13, 25, 50)
rows = []
for s in SUBJECTS:
    sets = lin.feature_sets(RAW[s]["F"])
    Y = ev.targets(s, "train")
    for name in ("HG-causal", "LMP+HG"):
        train, test = sets[name]
        for L in HISTORIES:
            dec, alpha, val_r, P, fit_s = fit_ridge(train, test, Y, history=L)
            if L == ev.HISTORY:
                r = ev.score(Y_TEST[s], P)["r"]  # 02's own run
            else:
                r = ev.log_run(
                    s,
                    name,
                    f"ridge-h{L}",
                    "test",
                    P,
                    notebook=NB,
                    causal=name in lin.CAUSAL_SETS,
                    n_params=dec.n_params,
                    fit_s=fit_s,
                    notes=f"alpha={alpha:g}; history {L} bins",
                )["r"]
            rows.append(
                dict(
                    subject=s,
                    model=f"ridge · {name}",
                    bins=L,
                    alpha=alpha,
                    val_r=val_r,
                    r=r,
                    lag_ms=output_lag(Y_TEST[s], P)[0],
                    n_params=dec.n_params,
                )
            )
hist = pd.DataFrame(rows)

WINDOWS, SEEDS = (13, 25, 50, 100), (0, 1, 2)
rows, P0 = [], {}
for s in SUBJECTS:
    X_tr, X_te = nw.load_input(s, "HG-causal")
    Y = ev.targets(s, "train")
    fit, val = ev.train_val_split(len(Y))
    for seed in SEEDS:
        ref = nw.NetDecoder.load(
            MODEL_DIR / f"final_sub{s}_HG-causal_gru_seed{seed}.pt"
        )  # 03's GRU, 100 bins
        for W in WINDOWS:
            path = MODEL_DIR / f"window{W}_sub{s}_HG-causal_gru_seed{seed}.pt"
            if W == ref.cfg["window"]:
                dec = ref
            elif path.exists():
                dec = nw.NetDecoder.load(path)
            else:
                dec = nw.NetDecoder("gru", "HG-causal", dict(ref.cfg, window=W), seed=seed).fit(
                    X_tr, Y, fit, val
                )
                dec.save(path)
            P = dec.predict(X_te)
            if seed == 0:
                P0[(s, W)] = (P, dec)
            rows.append(
                dict(
                    subject=s,
                    model="GRU · HG-causal",
                    bins=W,
                    seed=seed,
                    val_r=ev.score(Y[val], dec.predict(X_tr)[val])["r"],
                    r=ev.score(Y_TEST[s], P)["r"],
                    lag_ms=output_lag(Y_TEST[s], P)[0],
                    n_params=dec.n_params,
                )
            )
    if nw.DEVICE.type == "mps":
        torch.mps.empty_cache()
gru = pd.DataFrame(rows)

# log seed 0 of each new window (03 logs seed 0 too), with every seed's test r in the notes
for (s, W), g in gru.groupby(["subject", "bins"]):
    if W != 100:
        P, dec = P0[(s, W)]
        ev.log_run(
            s,
            "HG-causal",
            f"gru-w{W}",
            "test",
            P,
            notebook=NB,
            causal=True,
            n_params=dec.n_params,
            fit_s=dec.fit_s,
            notes=f"03's GRU settings with a {W}-bin window; test r by seed "
            + "/".join(f"{x:.3f}" for x in g.sort_values("seed").r)
            + "; seed 0 logged",
        )
hist = pd.concat([hist, gru], ignore_index=True)
hist.to_csv(TABLE_DIR / "08_history.csv", index=False)

# Compute and memory


def time_step(fn, n=300, warm=20):
    for _ in range(warm):
        fn()
    t = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        t.append((time.perf_counter() - t0) * 1000)
    return np.median(t), np.percentile(t, 99)


NETS = [
    ("final", "LMP+HG", "mlp", "mlp"),
    ("final", "LMP+HG", "fingerflex", "fingerflex"),
    ("final", "LMP+HG", "cnn+transformer", "cnn+transformer"),
    ("final", "LMP+HG", "gru", "gru"),
    ("final", "HG-causal", "gru", "gru"),
]
rows = []
for s in SUBJECTS:
    for tag, inp, arch, logged in NETS:
        dec = nw.NetDecoder.load(MODEL_DIR / f"{tag}_sub{s}_{inp}_{arch}_seed0.pt", device=CPU)
        dec.model.eval()
        W, D = dec.cfg["window"], dec.xs.m.size
        x = torch.randn(1, W, D)
        with torch.no_grad():
            with FlopCounterMode(display=False) as fc:
                dec.model(x)
            med, p99 = time_step(lambda: dec.model(x))
        rows.append(
            dict(
                subject=s,
                decoder=logged,
                features=inp,
                window=W,
                inputs_per_bin=D,
                n_params=dec.n_params,
                flops=fc.get_total_flops(),
                step_ms=med,
                step_p99_ms=p99,
            )
        )
    for inp in ("HG-causal", "LMP+HG"):
        train, _ = lin.feature_sets(RAW[s]["F"])[inp]
        Y = ev.targets(s, "train")
        dec = lin.RidgeDecoder(alphas=(ALPHA[(s, inp)],)).fit(train, Y, np.arange(len(Y)))
        w, z = dec.w[ALPHA[(s, inp)]], np.random.randn(len(dec.z_mean)).astype(np.float32)
        med, p99 = time_step(lambda: (z - dec.z_mean) @ w + dec.y_mean, n=2000)
        rows.append(
            dict(
                subject=s,
                decoder="ridge",
                features=inp,
                window=ev.HISTORY,
                inputs_per_bin=len(z) // ev.HISTORY,
                n_params=dec.n_params,
                flops=2 * w.size,
                step_ms=med,
                step_p99_ms=p99,
            )
        )
cost = pd.DataFrame(rows)
cost["param_kb"] = cost.n_params * 4 / 1024
cost["buffer_kb"] = cost.window * cost.inputs_per_bin * 4 / 1024
logged = runs.query('notebook in ["02_linear_decoders", "03_neural_decoders"]')[
    ["subject", "features", "decoder", "r", "fit_s"]
]
cost = cost.merge(logged, on=["subject", "features", "decoder"], how="left")
cost.to_csv(TABLE_DIR / "08_compute.csv", index=False)

# Robustness


def predict(kind, name, dec, A):
    """Test prediction of one decoder from features A: HG-causal (bins, electrodes); LMP+HG (bins, electrodes, 2)."""
    if kind == "ridge":
        return dec.predict([A] if name == "HG-causal" else [A[..., 0], A[..., 1]])
    return dec.predict(A[..., None] if name == "HG-causal" else A)


rng = np.random.default_rng(0)
LOST, SNR_DB = (0, 1, 2, 5, 10, 20), (np.inf, 40, 30, 20, 10, 0)
drop_rows, noise_rows = [], []
for s in SUBJECTS:
    d, F, Y = RAW[s], RAW[s]["F"], ev.targets(s, "train")
    feats = {
        "HG-causal": (F["hg_causal_train"], F["hg_causal_test"]),
        "LMP+HG": (
            np.stack([F["lmp_train"], F["hg_train"]], -1),
            np.stack([F["lmp_test"], F["hg_test"]], -1),
        ),
    }
    decs = {}
    for name, (A_tr, _) in feats.items():
        train = lin.feature_sets(F)[name][0]
        decs[("ridge", name)] = lin.RidgeDecoder(alphas=(ALPHA[(s, name)],)).fit(
            train, Y, np.arange(len(Y))
        )
        decs[("gru", name)] = nw.NetDecoder.load(MODEL_DIR / f"final_sub{s}_{name}_gru_seed0.pt")

    # 1. lost electrodes, replaced by their training mean
    n_el = F["hg_test"].shape[1]
    for k in LOST:
        for draw in range(1 if k == 0 else 10):
            lost = rng.choice(n_el, k, replace=False)
            for name, (A_tr, A_te) in feats.items():
                A = A_te.copy()
                A[:, lost] = A_tr.mean(0)[lost]
                for kind in ("ridge", "gru"):
                    drop_rows.append(
                        dict(
                            subject=s,
                            decoder=kind,
                            features=name,
                            lost=k,
                            draw=draw,
                            r=ev.score(Y_TEST[s], predict(kind, name, decs[(kind, name)], A))["r"],
                        )
                    )

    # 2. white noise on the 1-kHz test recording; features rebuilt with 01's paths and training statistics
    sc_c = ev.TrainScaler(outlier_z=None).fit(hg_causal_bands(clean_causal(d["X_train"], d["bad"])))
    sc_z = ev.TrainScaler(outlier_z=None).fit(
        hg_zero_phase_bands(clean_zero_phase(d["X_train"], d["bad"]))
    )
    good = np.setdiff1d(np.arange(d["X_test"].shape[1]), d["bad"])
    sd = sosfilt(CLEAN_SOS, d["X_test"], axis=0).std(0)  # each channel's power after cleaning
    f, psd = welch(clean_causal(d["X_test"], d["bad"]), fs=ev.FS, nperseg=1000, axis=0)
    hg_power = psd[(f >= 70) & (f <= 150)].mean(0)  # signal PSD inside high gamma
    for snr in SNR_DB:
        if np.isinf(snr):  # no noise: 01's features exactly
            X, hg_snr = d["X_test"], np.inf
        else:
            noise_sd = sd / 10 ** (snr / 20)
            X = d["X_test"] + rng.standard_normal(d["X_test"].shape) * noise_sd
            hg_snr = 10 * np.log10(
                np.median(hg_power / (2 * noise_sd[good] ** 2 / ev.FS))
            )  # white-noise PSD: 2σ²/fs
        hc = combine_bands(hg_causal_bands(clean_causal(X, d["bad"])), sc_c)
        xz = clean_zero_phase(X, d["bad"])
        A = {
            "HG-causal": hc,
            "LMP+HG": np.stack(
                [ev.binmean(xz).astype(np.float32), combine_bands(hg_zero_phase_bands(xz), sc_z)],
                -1,
            ),
        }
        for name in feats:
            for kind in ("ridge", "gru"):
                noise_rows.append(
                    dict(
                        subject=s,
                        decoder=kind,
                        features=name,
                        snr_db=snr,
                        hg_snr_db=hg_snr,
                        r=ev.score(Y_TEST[s], predict(kind, name, decs[(kind, name)], A[name]))[
                            "r"
                        ],
                    )
                )
    if nw.DEVICE.type == "mps":
        torch.mps.empty_cache()

lost_df, noise_df = pd.DataFrame(drop_rows), pd.DataFrame(noise_rows)
pd.concat([lost_df.assign(test="lost electrodes"), noise_df.assign(test="white noise")]).to_csv(
    TABLE_DIR / "08_robustness.csv", index=False
)
