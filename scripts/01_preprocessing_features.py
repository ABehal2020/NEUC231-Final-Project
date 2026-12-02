"""Convert 1-kHz ECoG into 40-ms feature bins. The offline and streaming decoders share the same training-based channel selection."""


# The original preprocessing code and documentation were drafted with Claude and revised by the authors.

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import scipy.io as sio
from scipy.signal import (
    butter,
    fftconvolve,
    filtfilt,
    hilbert,
    iirnotch,
    lfilter,
    sosfilt,
    sosfiltfilt,
)

from finger_flexion import evaluation as ev

DATA_DIR = ev.data_dir()  # folder holding sub1_comp.mat ... sub3_comp.mat
OUT_DIR = ev.FEATURE_DIR  # data/processed/features (git-ignored)
print("data:", DATA_DIR)
print("output:", OUT_DIR)

# Sampling and filter settings
FS = 1000  # Hz
BIN = 40  # samples per bin = 40 ms = one dataglove sample (25 Hz)
HP_HZ = 0.15  # high-pass cutoff (Hz) = the amplifier's own; removes residual drift only
LINE = (60, 120, 180)  # mains + harmonics below the 200-Hz hardware low-pass
HG_EDGES = np.geomspace(70, 150, 9)  # 8 log-spaced sub-bands (Chang-lab recipe)
WAV_FREQS = np.geomspace(4, 150, 30)  # 30 log-spaced Morlet centre frequencies
WAV_CYCLES = np.geomspace(3, 10, 30)  # cycles rise with frequency
EDGE_S = 0.5  # s of features flagged invalid at each segment edge (filter edge artefacts)
HISTORY = 13  # bins of past features fed to linear models (520 ms)
FINGERS = ["thumb", "index", "middle", "ring", "little"]
SCORED = [0, 1, 2, 4]  # ring finger not scored

# Load (cast to float64: the files mix int16 and int32)


def load_subject(s):
    d = sio.loadmat(
        DATA_DIR / f"sub{s}_comp.mat", variable_names=["train_data", "train_dg", "test_data"]
    )
    return (
        d["train_data"].astype(np.float64),
        d["train_dg"].astype(np.float64),
        d["test_data"].astype(np.float64),
    )


# Channel QC: uses the training signal only (no labels, no test data). The test set drops the same channels.


def find_bad_channels(X, sd_ratio=5.0, block_ratio=10.0):
    """Return the indices of channels that are either too noisy or have transient blow-ups."""
    sd = X.std(0)
    n = X.shape[0] // FS * FS
    bsd = X[:n].reshape(-1, FS, X.shape[1]).std(1)  # SD of each 1-s block, per channel
    burst = (bsd > block_ratio * np.median(bsd, 0)).any(
        0
    )  # transient blow-ups: signals greater than block_ratio * median SD in any 1-s block
    return np.where((sd > sd_ratio * np.median(sd)) | burst)[0]


# High-pass, line-noise removal, re-reference (common median) on the continuous signal


def highpass(X, lo=HP_HZ, order=4, causal=False):
    """Remove slow drift below lo Hz.

    1. Design a 4th-order Butterworth high-pass at lo Hz as second-order sections (stable at such a low cutoff).
    2. Apply it along time. The default is zero-phase (sosfiltfilt runs forward and backward); causal=True runs forward only (sosfilt).
    3. Return the filtered data.
    The amplifier already band-passes 0.15–200 Hz, so this only cleans up drift and no low-pass is needed."""
    sos = butter(order, lo, btype="high", fs=FS, output="sos")
    return sosfilt(sos, X, axis=0) if causal else sosfiltfilt(sos, X, axis=0)


def notch(X, causal=False, Q=30):
    """Remove mains noise at 60, 120 and 180 Hz.

    1. For each frequency in LINE, design a narrow IIR notch filter with quality factor Q.
    2. Apply it along time. The default is zero-phase (filtfilt runs forward and backward); causal=True runs forward only (lfilter).
    3. Return the filtered data.
    Causal mode uses only past samples, the same constraint a real-time decoder would have."""
    for f0 in LINE:
        b, a = iirnotch(f0, Q, fs=FS)
        X = lfilter(b, a, X, axis=0) if causal else filtfilt(b, a, X, axis=0)
    return X


def car(X, bad, median=True):
    """Common median reference (common average if median=False).

    1. Keep only the good channels (drop the indices in bad).
    2. At each time sample, compute the median across the good channels (the mean if median=False).
       The median is the default because one channel with burst artifacts barely moves it, while it would shift a mean.
    3. Subtract that common signal from every good channel. This removes noise shared by all contacts.
    4. Return the re-referenced data and the indices of the channels kept."""
    good = np.setdiff1d(np.arange(X.shape[1]), bad)
    Xg = X[:, good]
    ref = np.median(Xg, 1, keepdims=True) if median else Xg.mean(1, keepdims=True)
    return Xg - ref, good


# Binning: decompose at 1 kHz, then average into 40-ms bins


def binmean(Y):
    """Downsample 1-kHz data to 25 Hz by averaging.

    1. Trim Y so its length is a multiple of BIN (40 samples).
    2. Reshape it into consecutive 40-sample chunks.
    3. Average each chunk, so each output row lines up with one dataglove sample."""
    n = Y.shape[0] // BIN * BIN
    return Y[:n].reshape(-1, BIN, *Y.shape[1:]).mean(1)


def edge_mask(n_bins):
    """Mark bins near the start and end of a segment as unusable.

    1. Convert EDGE_S seconds to bins (0.5 s = 12 bins).
    2. Start with every bin marked valid.
    3. Mark the first and last 12 bins invalid, because filters ring at segment edges.
    4. Return the boolean mask."""
    k = int(EDGE_S * FS / BIN)
    m = np.ones(n_bins, bool)
    m[:k] = False
    m[-k:] = False
    return m


# Feature A — LMP / raw-voltage baseline (Schalk et al. 2007; Kubanek et al. 2009)


def lmp(X):
    """Local motor potential feature. Averaging acts as a crude low-pass filter."""
    return binmean(X)  # (bin, channels)


# Feature B — Chang-lab high gamma: 8 sub-bands → analytic amplitude² → log  (combined in cell 8)


def hg_bands(X, causal=False):
    """High-gamma power in 8 sub-bands from 70 to 150 Hz.

    1. Loop over the 8 log-spaced sub-bands in HG_EDGES.
    2. Band-pass the data with a 4th-order Butterworth filter for that band.
    3. Get power. By default: zero-phase filter, Hilbert transform, squared envelope. With causal=True: forward-only filter, then square the signal.
    4. Average power in 40-ms bins and take the log.
    5. Stack the bands into an array of shape (bins, channels, 8)."""
    out = []
    for lo, hi in zip(HG_EDGES[:-1], HG_EDGES[1:]):
        sos = butter(4, [lo, hi], btype="band", fs=FS, output="sos")
        if causal:
            p = (
                sosfilt(sos, X, axis=0) ** 2
            )  # causal power; the bin mean smooths over the past 40 ms
        else:
            p = np.abs(hilbert(sosfiltfilt(sos, X, axis=0), axis=0)) ** 2
        out.append(np.log(binmean(p)))
    return np.stack(out, -1).astype(np.float32)  # (bins, channels, 8)


# Feature C — complex Morlet scalogram (Cohen 2014, ch. 12–13): odd-length, centred, unit-gain kernels


def morlet_kernel(f, n_cycles):
    """Build one complex Morlet wavelet.

    1. Set the Gaussian width s from the cycle count and frequency. More cycles give a longer wavelet with a narrower frequency band.
    2. Build a time axis from -4s to +4s with an odd number of samples so the kernel is centred.
    3. Multiply the Gaussian by a complex sine wave at frequency f.
    4. Divide by the sum of absolute values so every frequency has the same gain."""
    s = n_cycles / (2 * np.pi * f)
    t = np.arange(-int(np.ceil(4 * s * FS)), int(np.ceil(4 * s * FS)) + 1) / FS
    w = np.exp(-(t**2) / (2 * s**2)) * np.exp(2j * np.pi * f * t)
    return w / np.abs(w).sum()


def wavelet_logpow(X):
    """Morlet time-frequency map (scalogram) for every channel.

    1. For each of the 30 centre frequencies, build the matching Morlet kernel.
    2. Convolve every channel with it (FFT convolution, output the same length as the input).
    3. Square the magnitude to get power, average in 40-ms bins, and take the log.
    4. Return an array of shape (bins, channels, 30), an image-like input for a CNN."""
    out = np.empty((X.shape[0] // BIN, X.shape[1], len(WAV_FREQS)), np.float32)
    for i, (f, n) in enumerate(zip(WAV_FREQS, WAV_CYCLES)):
        p = np.abs(fftconvolve(X, morlet_kernel(f, n)[:, None], mode="same", axes=0)) ** 2
        out[:, :, i] = np.log(binmean(p))
    return out  # (bins, channels, freqs) — image-like CNN input


# Normalization fitted on training rows only


class TrainScaler:
    """Z-score features using statistics learned from training rows only."""

    def fit(self, F, rows=None):
        """Learn the per-feature mean and SD.

        1. Use the given rows, or all rows if rows is None.
        2. Store the mean and SD of each feature over those rows. Add 1e-8 to the SD so we never divide by zero.
        3. Return self so calls can be chained."""
        rows = slice(None) if rows is None else rows
        self.m, self.s = F[rows].mean(0), F[rows].std(0) + 1e-8
        return self

    def transform(self, F):
        """Subtract the stored mean, divide by the stored SD and return float32.
        Apply the same fitted scaler to train and test so the test data never shapes the statistics."""
        return ((F - self.m) / self.s).astype(np.float32)


def hg_combine(B_train, B_test, rows=None):
    """Turn 8 high-gamma sub-bands into one value per channel (Chang-lab recipe).

    1. Fit a TrainScaler on the training band powers, optionally on the given rows only.
    2. Z-score both train and test band powers with those training statistics.
    3. Average across the 8 sub-bands.
    4. Return (train, test), each of shape (bins, channels)."""
    sc = TrainScaler().fit(B_train, rows)
    return sc.transform(B_train).mean(-1), sc.transform(B_test).mean(-1)


# History (past-only lags) and 5 CV folds


def add_history(F, L=HISTORY):
    """Give each time step the features from the previous L bins.

    1. Flatten the features to (time, n_features).
    2. Place L copies side by side, shifted back by 0, 1, ..., L-1 bins.
    3. Leave zeros in the first rows, where no past exists yet.
    Row t then holds features from t-12 to t (520 ms of past) and nothing from the future."""
    T = F.shape[0]
    F = F.reshape(T, -1)
    out = np.zeros((T, L * F.shape[1]), np.float32)

    for k in range(L):
        out[k:, k * F.shape[1] : (k + 1) * F.shape[1]] = F[: T - k]
    return out


def blocked_folds(T, K=5, gap=25):
    """Split time into contiguous cross-validation folds with a gap.

    1. Cut the T bins into K equal blocks in time order.
    2. For fold k, use block k for validation, skipping its first HISTORY bins so the lagged features don't reach into the previous block.
    3. Use every other bin for training, except a gap of `gap` bins (1 s) on each side of the validation block.
    4. Yield (train indices, validation indices) for each fold.
    The signals are smooth, so neighbouring bins are nearly identical. The gap keeps those near-copies out of training."""
    edges = np.linspace(0, T, K + 1).astype(int)
    for k in range(K):
        va = np.arange(edges[k] + HISTORY, edges[k + 1])
        tr = np.setdiff1d(np.arange(HISTORY, T), np.arange(edges[k] - gap, edges[k + 1] + gap))
        yield tr, va


# Run one subject end-to-end and save


def process_subject(s, make_wavelets=True):
    """Run the whole preprocessing pipeline for one subject and save it."""

    # The same training-derived channel mask is applied to both recordings.
    Xtr, dg, Xte = load_subject(s)

    # 2. Find bad channels on the training ECoG only and print them. The test set drops the same channels.
    bad = find_bad_channels(Xtr)
    print(f"sub{s}: dropping channels {bad.tolist()}")

    out, timing, bands = {"bad": bad, "y_train": binmean(dg).astype(np.float32)}, {}, {}

    # 4. Feature extraction for  train and test separately
    for split, X in (("train", Xtr), ("test", Xte)):
        # high-pass → notch → common median reference (zero-phase)
        t0 = time.time()
        Xhp = highpass(X)
        Xn = notch(Xhp)
        Xrn, good = car(Xn, bad)
        timing["hp+notch+car"] = time.time() - t0
        out[f"raw_{split}"] = Xrn.astype(np.float32)

        # Compute LMP
        t0 = time.time()
        out[f"lmp_{split}"] = lmp(Xrn).astype(np.float32)
        timing["lmp"] = time.time() - t0

        # Compute high-gamma band powers
        t0 = time.time()
        bands[split] = hg_bands(Xrn)  # zero phase
        timing["hg"] = time.time() - t0

        # Causal path: same order, forward-only filters (what a real-time decoder can do; see 07)
        t0 = time.time()
        Xc, _ = car(notch(highpass(X, causal=True), causal=True), bad)
        bands[split + "_causal"] = hg_bands(Xc, causal=True)
        timing["causal hp+notch+car+hg"] = time.time() - t0
        out[f"valid_{split}"] = edge_mask(out[f"lmp_{split}"].shape[0]).astype(np.float32)

        # Compute the wavelet scalogram
        if make_wavelets:
            t0 = time.time()
            out[f"wav_{split}"] = wavelet_logpow(Xrn).astype(np.float32)
            timing["wavelet"] = time.time() - t0

    # 5. Combine the high-gamma sub-bands using training-only z-scoring.
    out["hg_train"], out["hg_test"] = hg_combine(bands["train"], bands["test"])
    out["hg_causal_train"], out["hg_causal_test"] = hg_combine(
        bands["train_causal"], bands["test_causal"]
    )
    out["good"] = good

    # 6. Save: binned features for the decoders; 1-kHz voltage separately (large, only the raw-input network needs it)
    raw = {k: out.pop(k) for k in ("raw_train", "raw_test")}
    ev.save_features(s, "binned", **out)
    ev.save_features(s, "raw1khz", **raw, good=out["good"])

    # compute time cost for each segment of the pipeline
    print(
        f"sub{s}: seconds per {X.shape[0] / FS:.0f}-s test segment →",
        {k: round(v, 1) for k, v in timing.items()},
    )
    return out


# Feature screen — ridge + blocked 5-fold CV inside TRAINING only


def ridge_cv(feats, Y, alphas=(1e2, 1e3, 1e4, 1e5)):
    """Score feature sets with ridge regression and blocked 5-fold CV inside the training data.

    For each fold from blocked_folds:
    1. Z-score each feature set using statistics from that fold's training rows only, then flatten it.
    2. Concatenate the feature sets, add 13 bins of history, and centre with the training mean.
    3. Choose the ridge penalty: fit on the first 80% of the training rows, score on the last 20%, and keep the alpha with the best mean r over the scored fingers.
    4. Refit on all training rows with that alpha using the closed-form solution w = (Z'Z + alpha*I)^-1 Z'y.
    5. Predict the validation block and record Pearson r for thumb, index, middle and little.
    Returns an array of shape (folds, 4)."""

    T = len(Y)
    res = []

    for tr, va in blocked_folds(T):
        # 1. Z-score each feature set using statistics from that fold's training rows only, then flatten it.
        Fs = [
            TrainScaler().fit(f, tr).transform(f).reshape(T, -1) for f in feats
        ]  # scaler fit on fold-train

        # 2. Concatenate the feature sets, add 13 bins of history, and centre with the training mean.
        Z = add_history(np.concatenate(Fs, 1))
        mu = Z[tr].mean(0)
        Z -= mu
        ym = Y[tr].mean(0)

        # ridge regression closed-form solution: w = (Z'Z + alpha*I)^-1 Z'y.
        def fit(rows, a):
            return np.linalg.solve(
                Z[rows].T @ Z[rows] + a * np.eye(Z.shape[1]),
                Z[rows].T @ (Y[rows] - Y[rows].mean(0)),
            )

        # 3. Choose the ridge penalty: fit on the first 80% of the training rows, score on the last 20%, and keep the alpha with the best mean r over the scored fingers.
        itr, iva = (
            tr[: int(0.8 * len(tr))],
            tr[int(0.8 * len(tr)) :],
        )  # nested: pick alpha inside train
        score = lambda P, rows: np.mean([np.corrcoef(P[:, j], Y[rows, j])[0, 1] for j in SCORED])
        a = max(alphas, key=lambda a: score(Z[iva] @ fit(itr, a), iva))

        # 4. Refit with the best alpha
        P = Z[va] @ fit(tr, a) + ym

        # 5. Predict the validation block and record Pearson r for thumb, index, middle and little.
        res.append([np.corrcoef(P[:, j], Y[va, j])[0, 1] for j in SCORED])
    return np.array(res)


def main():
    """Write features and evaluate the sensitivity to the high-pass cutoff."""
    for subject in (1, 2, 3):
        process_subject(subject)

    # High-pass cutoff check

    cut_rows = []
    for s in (1, 2, 3):
        Xtr, dg, _ = load_subject(s)
        bad, y = find_bad_channels(Xtr), binmean(dg)
        for fc in (0.05, 0.1, 0.15, 0.25, 0.5):
            L = lmp(car(notch(highpass(Xtr, lo=fc)), bad)[0])
            cut_rows.append({"subject": s, "cutoff (Hz)": fc, "LMP r": ridge_cv([L], y).mean()})

    cuts = pd.DataFrame(cut_rows).pivot(index="cutoff (Hz)", columns="subject", values="LMP r")
    cuts["mean"] = cuts.mean(1)
    print(cuts.round(3).to_string())


if __name__ == "__main__":
    main()
