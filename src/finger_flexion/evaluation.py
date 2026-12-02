"""Shared data access, chronological splits, performance metrics and run records."""

from __future__ import annotations

import pickle
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio

# ── 1 · Paths and constants ───────────────────────────────────────────────────
FS = 1000  # ECoG sampling rate (Hz)
BIN = 40  # samples per bin: 40 ms = one dataglove sample (25 Hz)
HISTORY = 13  # bins of past features a decoder may see (520 ms)
VAL_FRAC = 0.2  # last 20 % of the training recording validates
GAP = 25  # bins (1 s) dropped between fit and validation rows
FINGERS = ("thumb", "index", "middle", "ring", "little")
SCORED = (0, 1, 2, 4)  # the competition does not score the ring finger

ROOT = Path(__file__).resolve().parents[2]
FEATURE_DIR = ROOT / "data" / "processed" / "features"
RESULTS_DIR = ROOT / "outputs"
RUNS_DIR = RESULTS_DIR / "runs"  # one CSV per notebook, for reproducible comparisons
PRED_DIR = RESULTS_DIR / "predictions"  # one pickle per run
FIG_DIR = RESULTS_DIR / "figures"


def data_dir() -> Path:
    """Directory containing the original competition recordings and test labels."""
    return ROOT / "data" / "raw"


# ── 2 · Data ──────────────────────────────────────────────────────────────────
def load_subject(s: int):
    """Load one subject's training recording and test ECoG at 1 kHz.

    1. Read train_data, train_dg and test_data from sub{s}_comp.mat.
    2. Cast to float64 (the files mix int16 and int32).
    Returns (X_train, dg_train, X_test). The test glove is NOT returned: only `targets(s, 'test')` opens it."""
    d = sio.loadmat(
        data_dir() / f"sub{s}_comp.mat", variable_names=["train_data", "train_dg", "test_data"]
    )
    return (
        d["train_data"].astype(np.float64),
        d["train_dg"].astype(np.float64),
        d["test_data"].astype(np.float64),
    )


def binmean(Y: np.ndarray) -> np.ndarray:
    """Average 1-kHz samples into 40-ms bins so each row lines up with one dataglove sample."""
    n = Y.shape[0] // BIN * BIN
    return Y[:n].reshape(-1, BIN, *Y.shape[1:]).mean(1)


def targets(s: int, split: str) -> np.ndarray:
    """True finger positions at 25 Hz, shape (bins, 5).

    1. 'train': the whole binned training glove.
    2. 'fit' / 'val': the training rows chosen by `train_val_split`.
    3. 'test': the binned competition test glove (sub{s}_testlabels.mat). This is the only place it is read."""
    if split == "test":
        dg = sio.loadmat(data_dir() / f"sub{s}_testlabels.mat", variable_names=["test_dg"])[
            "test_dg"
        ]
        return binmean(dg.astype(np.float64))
    dg = sio.loadmat(data_dir() / f"sub{s}_comp.mat", variable_names=["train_dg"])["train_dg"]
    y = binmean(dg.astype(np.float64))
    if split == "train":
        return y
    fit, val = train_val_split(len(y))
    return y[{"fit": fit, "val": val}[split]]


# ── 3 · Split and leakage-safe helpers ───────────────────────────────────────
def train_val_split(T: int, val_frac: float = VAL_FRAC, gap: int = GAP, history: int = HISTORY):
    """Chronological fit / validation split inside the training recording.

    1. Cut the T training bins at (1 - val_frac): earlier bins fit the model, later bins validate it.
    2. Drop `gap` bins (1 s) before the cut from the fit rows. Neighbouring bins are near-copies, so this
       keeps validation targets out of training.
    3. Drop the first `history` bins, which have no full past.
    Returns (fit_idx, val_idx). The competition test recording is never touched here."""
    cut = int(round((1 - val_frac) * T))
    return np.arange(history, cut - gap), np.arange(cut, T)


class TrainScaler:
    """Z-score features with statistics from training rows only.

    Values more than `outlier_z` SD from the training mean are set to 0 (the training mean), so a channel
    that fails mid-session cannot swamp the decoder (sub3's test recording has one; see 02). The 10-SD
    default matches 01's bad-channel ratio and touches < 0.01 % of training values. Pass outlier_z=None
    for raw z-scores."""

    def __init__(self, outlier_z: float | None = 10.0):
        self.outlier_z = outlier_z

    def fit(self, F: np.ndarray, rows=None) -> "TrainScaler":
        """Store the per-feature mean and SD of F[rows] (all rows if None). Return self."""
        rows = slice(None) if rows is None else rows
        self.m, self.s = F[rows].mean(0), F[rows].std(0) + 1e-8
        return self

    def transform(self, F: np.ndarray) -> np.ndarray:
        """Apply the stored training statistics to any split, set outliers to 0, return float32."""
        Z = (F - self.m) / self.s
        if self.outlier_z is not None:
            Z = np.where(np.abs(Z) > self.outlier_z, 0.0, Z)
        return Z.astype(np.float32)


def add_history(F: np.ndarray, L: int = HISTORY) -> np.ndarray:
    """Give each bin the features of the previous L bins (past only).

    1. Flatten the features to (time, n_features).
    2. Place L copies side by side, shifted back by 0, 1, ..., L-1 bins.
    3. Leave zeros where no past exists yet.
    Row t then holds bins t-L+1 ... t and nothing from the future."""
    T = F.shape[0]
    F = F.reshape(T, -1)
    out = np.zeros((T, L * F.shape[1]), np.float32)
    for k in range(L):
        out[k:, k * F.shape[1] : (k + 1) * F.shape[1]] = F[: T - k]
    return out


# ── 4 · Metrics and chance level ──────────────────────────────────────────────
def score(y_true: np.ndarray, y_pred: np.ndarray, fingers=SCORED) -> dict:
    """Score a prediction on the fingers the competition scores.

    1. Keep rows where every prediction is finite (models may leave their first rows NaN).
    2. Per finger: Pearson r (does the trajectory have the right shape?), R² = 1 − SSE/SST (fraction of
       variance explained; negative when worse than predicting the mean) and MSE (glove units²).
    3. Average each metric over the scored fingers.
    Returns {'r', 'r2', 'mse', 'r_thumb', 'r_index', 'r_middle', 'r_little'}."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"shape mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}")
    keep = np.isfinite(y_pred).all(1)
    yt, yp = y_true[keep], y_pred[keep]
    out, rs, r2s, mses = {}, [], [], []
    for j in fingers:
        a, b = yt[:, j], yp[:, j]
        r = np.corrcoef(a, b)[0, 1] if a.std() > 1e-12 and b.std() > 1e-12 else np.nan
        mse = np.mean((a - b) ** 2)
        rs.append(r)
        mses.append(mse)
        r2s.append(1 - mse / a.var())
        out[f"r_{FINGERS[j]}"] = r
    out.update(
        r=np.nanmean(rs) if np.isfinite(rs).any() else np.nan, r2=np.mean(r2s), mse=np.mean(mses)
    )
    return out


def chance_r(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n: int = 1000,
    min_shift: int = 250,
    seed: int = 0,
    fingers=SCORED,
) -> float:
    """95th percentile of mean r under a circular-shift null.

    1. Repeat n times: roll the whole prediction (all fingers together) by a random shift of at least
       min_shift bins (10 s).
    2. Correlate the shifted prediction with the true trace and average r over the scored fingers.
    3. Return the 95th percentile. Shifting keeps the prediction's smoothness, so this null is fairer than
       shuffling single samples. A decoder whose r does not beat it has learned nothing."""
    keep = np.isfinite(y_pred).all(1)
    yt, yp = y_true[keep][:, fingers], y_pred[keep][:, fingers]
    if (yp.std(0) < 1e-12).any():
        return np.nan  # a constant prediction has no correlation to shift
    zt = (yt - yt.mean(0)) / yt.std(0)
    zp = (yp - yp.mean(0)) / yp.std(0)
    rng = np.random.default_rng(seed)
    null = [
        np.mean(zt * np.roll(zp, k, axis=0))
        for k in rng.integers(min_shift, len(yt) - min_shift, n)
    ]
    return float(np.percentile(null, 95))


def to_1khz(y_pred: np.ndarray, n_samples: int) -> np.ndarray:
    """Linearly interpolate 25-Hz predictions to 1 kHz, the rate published scores use.

    Each bin is placed at the centre of its 40 samples; samples outside the first and last bin hold
    those bins' values."""
    centres = np.arange(len(y_pred)) * BIN + (BIN - 1) / 2
    t = np.arange(n_samples)
    return np.stack([np.interp(t, centres, y_pred[:, j]) for j in range(y_pred.shape[1])], 1)


# ── 5 · Feature and run storage ───────────────────────────────────────────────
def save_features(s: int, name: str, **arrays) -> Path:
    """Save one subject's arrays to data/processed/features/sub{s}_{name}.pkl (git-ignored)."""
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FEATURE_DIR / f"sub{s}_{name}.pkl"
    with open(path, "wb") as f:
        pickle.dump(arrays, f, protocol=pickle.HIGHEST_PROTOCOL)
    return path


def load_features(s: int, name: str) -> dict:
    """Load the dict saved by `save_features`."""
    with open(FEATURE_DIR / f"sub{s}_{name}.pkl", "rb") as f:
        return pickle.load(f)


def run_id(subject: int, features: str, decoder: str, split: str) -> str:
    """File-safe id, e.g. 'sub1_LMP+HG_ridge_test'."""
    clean = lambda x: re.sub(r"[^A-Za-z0-9+.-]", "-", str(x))
    return f"sub{subject}_{clean(features)}_{clean(decoder)}_{split}"


def log_run(
    subject: int,
    features: str,
    decoder: str,
    split: str,
    y_pred: np.ndarray,
    *,
    notebook: str,
    causal: bool | None = None,
    n_params: int | None = None,
    fit_s: float | None = None,
    ms_per_bin: float | None = None,
    notes: str = "",
) -> dict:
    """Score a prediction, save it, and record one row in outputs/runs/<notebook>.csv.

    1. Get the true targets for the split ('val' or 'test') with `targets`. y_pred must have the same
       shape: (bins, 5), NaN where the model cannot predict.
    2. Score it (`score`), add the chance level (`chance_r`) and, on test, r on the 1-kHz view.
    3. Save y_true and y_pred to outputs/predictions/<run_id>.pkl so downstream analyses can plot
       without retraining.
    4. Replace any earlier row with the same run_id (re-running a cell overwrites, never duplicates).
    Extra columns for notebook 08: causal, n_params, fit_s (training seconds), ms_per_bin (decode time for
    one 40-ms bin; real time needs < 40). Returns the row as a dict."""
    if split not in ("val", "test"):
        raise ValueError("split must be 'val' or 'test'")
    y_true = targets(subject, split)
    y_pred = np.asarray(y_pred, float)
    row = dict(
        run_id=run_id(subject, features, decoder, split),
        subject=subject,
        features=features,
        decoder=decoder,
        split=split,
        **score(y_true, y_pred),
        chance_r95=chance_r(y_true, y_pred),
    )
    if split == "test":
        dg = sio.loadmat(data_dir() / f"sub{subject}_testlabels.mat", variable_names=["test_dg"])[
            "test_dg"
        ]
        row["r_1khz"] = score(dg.astype(float), to_1khz(y_pred, len(dg)))["r"]
    row.update(
        causal=causal,
        n_params=n_params,
        fit_s=fit_s,
        ms_per_bin=ms_per_bin,
        notebook=notebook,
        timestamp=datetime.now().isoformat(timespec="seconds"),
        notes=notes,
    )

    PRED_DIR.mkdir(parents=True, exist_ok=True)
    with open(PRED_DIR / f"{row['run_id']}.pkl", "wb") as f:
        pickle.dump(dict(y_true=y_true.astype(np.float32), y_pred=y_pred.astype(np.float32)), f)

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    path = RUNS_DIR / f"{notebook}.csv"
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if len(old):
        old = old[old.run_id != row["run_id"]]
    pd.concat([old, pd.DataFrame([row])], ignore_index=True).to_csv(path, index=False)
    return row


def load_runs() -> pd.DataFrame:
    """Every logged run from every notebook, one row each."""
    files = sorted(RUNS_DIR.glob("*.csv"))
    return (
        pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame()
    )


def load_prediction(rid: str) -> dict:
    """{'y_true', 'y_pred'} saved by `log_run` for one run_id."""
    with open(PRED_DIR / f"{rid}.pkl", "rb") as f:
        return pickle.load(f)
