"""Fit ordinary least squares, ridge regression and a Kalman filter. Choose penalties and state dimensions on the validation recording and score each feature set on the held-out test recording."""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from finger_flexion import evaluation as ev  # split, metrics, chance level, run log (see 00)
from finger_flexion import linear as lin  # feature sets + ridge decoder (shared with 05, 07 and 08)

NB = "02_linear_decoders"  # ev.log_run writes to outputs/runs/<NB>.csv

# Ridge (and plain least squares)


def run_ridge(s, name, tr, te):
    """Tune, refit and test one ridge decoder.

    1. Fit every alpha on the fit rows; keep the alpha with the best validation R².
    2. Log the validation prediction of that alpha (split='val').
    3. Refit the chosen alpha and alpha = 0 on all training rows; predict every test bin once.
    4. Log both on the test set as decoder 'ridge' and 'ols' (plain least squares).
    Returns the validation curve (one row per alpha)."""
    Y = ev.targets(s, "train")
    fit, val = ev.train_val_split(len(Y))
    causal = name in lin.CAUSAL_SETS

    # 1. Tune alpha on the validation rows
    dec = lin.RidgeDecoder().fit(tr, Y, fit)
    curve = pd.DataFrame(
        [{"alpha": a, **ev.score(Y[val], dec.predict(tr, a)[val])} for a in dec.alphas]
    )
    best = float(curve.loc[curve.r2.idxmax(), "alpha"])

    # 2. Log the validation score
    ev.log_run(
        s,
        name,
        "ridge",
        "val",
        dec.predict(tr, best)[val],
        notebook=NB,
        causal=causal,
        notes=f"alpha={best:g}",
    )

    # 3–4. Refit on all training rows, test once
    t0 = time.time()
    final = lin.RidgeDecoder(alphas=(best, 0.0)).fit(tr, Y, np.arange(len(Y)))
    fit_s = time.time() - t0
    for decoder, a in (("ridge", best), ("ols", 0.0)):
        t0 = time.time()
        P = final.predict(te, a)
        ms = (time.time() - t0) * 1000 / len(P)
        ev.log_run(
            s,
            name,
            decoder,
            "test",
            P,
            notebook=NB,
            causal=causal,
            n_params=final.n_params,
            fit_s=fit_s,
            ms_per_bin=ms,
            notes=f"alpha={a:g}",
        )
    return curve.assign(subject=s, features=name)


# Kalman filter (Add smooth-movement prior that ridge lacks)

N_PCS = (10, 40, 160)


def pca(Z, rows, k):
    """Principal axes of Z[rows]: returns (mean, the first k axes as columns)."""
    mu = Z[rows].mean(0)
    _, _, Vt = np.linalg.svd(Z[rows] - mu, full_matrices=False)
    return mu, Vt[:k].T


def fit_kalman(O, Y, rows):
    """Fit the Kalman matrices on consecutive training rows.

    1. State x_t = [positions, velocities] (10 values); observations O_t (PCA components). Centre both.
    2. A, W: least squares x_t ≈ A x_{t-1}; W is the residual covariance.
    3. H, Q: least squares O_t ≈ H x_t; Q is the residual covariance.
    Returns dict(A, W, H, Q, P0, x_mean, o_mean)."""
    rows = np.asarray(rows)
    assert (np.diff(rows) == 1).all(), "rows must be consecutive"
    vel = np.vstack([np.zeros((1, Y.shape[1])), np.diff(Y, axis=0)])
    X, O = np.hstack([Y, vel])[rows], O[rows]
    x_mean, o_mean = X.mean(0), O.mean(0)
    X, O = X - x_mean, O - o_mean
    A = np.linalg.lstsq(X[:-1], X[1:], rcond=None)[0].T
    W = np.cov((X[1:] - X[:-1] @ A.T).T)
    H = np.linalg.lstsq(X, O, rcond=None)[0].T
    Q = np.cov((O - X @ H.T).T)
    return dict(A=A, W=W, H=H, Q=Q, P0=np.cov(X.T), x_mean=x_mean, o_mean=o_mean)


def kalman_filter(K, O):
    """Run the filter one bin at a time (causal): predict with A, then correct with each new observation.
    Returns the finger positions, shape (bins, 5)."""
    A, W, H, Q = K["A"], K["W"], K["H"], K["Q"]
    x, P = np.zeros(len(A)), K["P0"]
    out = np.empty((len(O), 5))
    for t, o in enumerate(O - K["o_mean"]):
        x, P = A @ x, A @ P @ A.T + W  # predict
        G = np.linalg.solve(H @ P @ H.T + Q, H @ P).T  # gain = P H' (H P H' + Q)⁻¹
        x, P = x + G @ (o - H @ x), P - G @ H @ P  # update
        out[t] = x[:5]
    return out + K["x_mean"][:5]


def run_kalman(s, name, tr, te):
    """Choose the number of PCA components by validation r, refit on all training rows, test once.
    Logs decoder 'kalman' on val and test; returns the validation curve."""
    Y = ev.targets(s, "train")
    fit, val = ev.train_val_split(len(Y))
    causal = name in lin.CAUSAL_SETS

    # 1. Tune the number of components (observations: the ridge design, scalers from fit rows)
    Z = lin.RidgeDecoder().fit_scalers(tr, fit).design(tr)
    mu, V = pca(Z, fit, max(N_PCS))
    curve = []
    for k in N_PCS:
        O = (Z - mu) @ V[:, :k]
        P = kalman_filter(fit_kalman(O, Y, fit), O)
        curve.append({"n_pc": k, **ev.score(Y[val], P[val])})
    curve = pd.DataFrame(curve)
    k = int(curve.loc[curve.r.idxmax(), "n_pc"])
    O = (Z - mu) @ V[:, :k]
    ev.log_run(
        s,
        name,
        "kalman",
        "val",
        kalman_filter(fit_kalman(O, Y, fit), O)[val],
        notebook=NB,
        causal=causal,
        notes=f"n_pc={k}",
    )

    # 2. Refit on all training rows, test once
    rows = np.arange(ev.HISTORY, len(Y))
    t0 = time.time()
    dz = lin.RidgeDecoder().fit_scalers(tr, rows)
    Ztr, Zte = dz.design(tr), dz.design(te)
    mu, V = pca(Ztr, rows, k)
    K = fit_kalman((Ztr - mu) @ V, Y, rows)
    fit_s = time.time() - t0
    t0 = time.time()
    P = kalman_filter(K, (Zte - mu) @ V)
    ms = (time.time() - t0) * 1000 / len(P)
    P[: ev.HISTORY] = np.nan
    n_params = V.size + sum(K[m].size for m in ("A", "W", "H", "Q"))
    ev.log_run(
        s,
        name,
        "kalman",
        "test",
        P,
        notebook=NB,
        causal=causal,
        n_params=n_params,
        fit_s=fit_s,
        ms_per_bin=ms,
        notes=f"n_pc={k}",
    )
    return curve.assign(subject=s, features=name)


# Run every subject × feature set

for s in (1, 2, 3):
    F = ev.load_features(s, "binned")
    for name, (tr, te) in lin.feature_sets(F).items():
        t0 = time.time()
        run_ridge(s, name, tr, te)
        run_kalman(s, name, tr, te)
        print(f"sub{s} {name:10s} {time.time() - t0:5.1f} s")
