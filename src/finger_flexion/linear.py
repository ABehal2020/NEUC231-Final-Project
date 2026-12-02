"""Feature construction and closed-form ridge regression."""

from __future__ import annotations

import numpy as np

from .evaluation import HISTORY, TrainScaler, add_history

# ── 1 · Feature sets ──────────────────────────────────────────────────────────
WAV_FREQS = np.geomspace(4, 150, 30)  # Morlet centre frequencies, as in 01
WAV_BANDS = [(4, 8), (8, 13), (13, 30), (30, 70), (70, 110), (110, 150)]  # Hz: theta … high gamma
CAUSAL_SETS = {
    "HG-causal"
}  # every other set uses a zero-phase filter somewhere in 01, so it sees the future


def wavelet_bands(W: np.ndarray) -> np.ndarray:
    """Average the scalogram's 30 frequencies into the 6 bands in WAV_BANDS.

    1. For each band, find the Morlet frequencies inside it.
    2. Average the log power over those frequencies.
    3. Return an array of shape (bins, channels, 6)."""
    return np.stack(
        [W[..., (WAV_FREQS >= lo) & (WAV_FREQS <= hi)].mean(-1) for lo, hi in WAV_BANDS], -1
    )


def feature_sets(F: dict) -> dict:
    """Return {name: (train arrays, test arrays)} from the dict 01 saves.

    1. 'LMP', 'HG', 'LMP+HG' and 'Wavelet' (6 bands): the feature comparison for both reports.
    2. 'HG-causal': high gamma from forward-only filters, the only fully causal set (01 computes LMP with a
       zero-phase high-pass). 08 compares it with 'HG' for the latency trade-off; 07 runs it in the loop."""
    return {
        "LMP": ([F["lmp_train"]], [F["lmp_test"]]),
        "HG": ([F["hg_train"]], [F["hg_test"]]),
        "LMP+HG": ([F["lmp_train"], F["hg_train"]], [F["lmp_test"], F["hg_test"]]),
        "Wavelet": ([wavelet_bands(F["wav_train"])], [wavelet_bands(F["wav_test"])]),
        "HG-causal": ([F["hg_causal_train"]], [F["hg_causal_test"]]),
    }


# ── 2 · Ridge decoder ─────────────────────────────────────────────────────────
ALPHAS = (1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6)


class RidgeDecoder:
    """Z-score → past history → closed-form ridge, fitted for several penalties at once.

    It keeps its scalers, so it can be applied to any recording (test set, another subject, a stream).
    Weight layout: w has shape (history × n_features, 5); row k·n_features + i is feature i at lag k bins
    (lag 0 = current bin). Features are the arrays in the order given, each flattened (channels, bands)."""

    def __init__(self, alphas=ALPHAS, history: int = HISTORY):
        self.alphas = tuple(alphas)
        self.history = history

    def design(self, arrays) -> np.ndarray:
        """Inputs for any recording: z-score each array with the fitted scalers, flatten, concatenate, add
        `history` bins of past. Rows before a full past exists hold zeros."""
        T = arrays[0].shape[0]
        Fs = [sc.transform(a).reshape(T, -1) for sc, a in zip(self.scalers, arrays)]
        return add_history(np.concatenate(Fs, 1), self.history)

    def fit_scalers(self, arrays, rows: np.ndarray) -> "RidgeDecoder":
        """Fit one TrainScaler per array on `rows` only, so `design` works without fitting weights."""
        self.scalers = [TrainScaler().fit(a, rows) for a in arrays]
        return self

    def fit(self, arrays, Y: np.ndarray, rows: np.ndarray) -> "RidgeDecoder":
        """Fit every penalty in self.alphas on the given training rows.

        1. Keep the rows that have a full past; fit one TrainScaler per array on them (statistics never see
           other rows).
        2. Build the design matrix.
        3. Centre Z and Y with their means over those rows (the intercept is the Y mean).
        4. Eigendecompose the Gram matrix Z'Z = V diag(λ) V' once.
        5. For each alpha: w = V diag(1 / (λ + alpha)) V' Z'Y. alpha = 0 is plain least squares; directions
           with λ ≈ 0 are dropped (pseudo-inverse) instead of dividing by zero.
        Returns self, with self.w = {alpha: weights}."""
        rows = np.asarray(rows)
        rows = rows[rows >= self.history - 1]
        self.fit_scalers(arrays, rows)
        Z = self.design(arrays)[rows].astype(np.float64)
        y = Y[rows].astype(np.float64)
        self.z_mean, self.y_mean = Z.mean(0), y.mean(0)
        Z -= self.z_mean
        lam, V = np.linalg.eigh(Z.T @ Z)
        VtZy = V.T @ (Z.T @ (y - self.y_mean))
        keep = lam > lam.max() * 1e-10
        self.w = {}
        for a in self.alphas:
            inv = np.where(keep, 1.0 / np.maximum(lam + a, 1e-300), 0.0)
            self.w[a] = V @ (inv[:, None] * VtZy)
        self.n_params = self.w[self.alphas[0]].size + self.y_mean.size
        return self

    def predict(self, arrays, alpha: float | None = None) -> np.ndarray:
        """Predicted finger positions, shape (bins, 5). The first `history` rows (no full past) are NaN.
        alpha defaults to the first penalty in self.alphas."""
        w = self.w[self.alphas[0] if alpha is None else alpha]
        P = (self.design(arrays) - self.z_mean) @ w + self.y_mean
        P[: self.history] = np.nan
        return P
