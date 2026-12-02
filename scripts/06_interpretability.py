"""Recompute the NEUC231 interpretation measurements on validation rows with saved GRUs."""

import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr, wasserstein_distance

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from finger_flexion import evaluation as ev, linear as lin, networks as nw

SUBJECTS = (1, 2, 3)
SCORED = [ev.FINGERS[j] for j in ev.SCORED]
FEATS = ("LMP", "HG")
CLASSES = ["rest", *ev.FINGERS]


def analysis_rows(s, step=1):
    """Validation rows of subject s's training recording (00's split), every `step`-th bin."""
    return ev.train_val_split(len(ev.targets(s, "train")))[1][::step]


def integrated_gradients(model, x, finger, steps=200):
    """Attribution of one finger's output to every input element of the windows x.

    1. Baseline: zeros, i.e. every input at its training mean (inputs are z-scored).
    2. Walk from the baseline to x in `steps` equal steps, taking the midpoint of each step.
    3. Average the gradients of the finger's output along that path.
    4. Multiply by (x − baseline). Returns a tensor shaped like x: (windows, window bins, inputs)."""
    grads = torch.zeros_like(x)
    for a in (torch.arange(steps) + 0.5) / steps:
        xa = (a * x).requires_grad_(True)
        out = model(xa)[:, finger].sum()  # windows are independent, so one backward pass serves all
        grads += torch.autograd.grad(out, xa)[0]
    return x * grads / steps


def saliency(dec, X, rows, steps=200):
    """Mean |integrated gradients| of every scored finger for one network.

    1. Scale X with the network's training scaler and cut each row's causal window, as NetDecoder does.
    2. Run integrated_gradients for each scored finger.
    3. Completeness check: Σ attributions vs f(x) − f(0) per window; keep the worst relative error.
    4. Return (|attribution| averaged over windows, shape (finger, window bins, inputs), worst error)."""
    x = dec._windows(dec._scale(X), rows)
    maps, err = [], 0.0
    for j in ev.SCORED:
        A = integrated_gradients(dec.model, x, j, steps)
        with torch.no_grad():
            gap = dec.model(x)[:, j] - dec.model(torch.zeros_like(x))[:, j]
        err = max(err, ((A.sum((1, 2)) - gap).abs().max() / gap.abs().max()).item())
        maps.append(A.abs().mean(0).detach().numpy())
    return np.stack(maps), err


def top_electrode_overlap(SAL, W, top=3):
    """Per subject and scored finger: the Wavelet30 GRU's top electrodes in high gamma, ridge's, and how many they share."""
    rows = []
    for s in SUBJECTS:
        gru = SAL[s].sum(1)[..., lin.WAV_FREQS >= 70].sum(-1)  # (finger, electrode)
        for c, (j, f) in enumerate(zip(ev.SCORED, SCORED)):
            g = np.argsort(gru[c])[::-1][:top]
            r = np.argsort(np.abs(W[s][..., j]).sum((0, 1)))[::-1][:top]
            rows.append(
                {
                    "subject": s,
                    "finger": f,
                    "GRU (Wavelet30, ≥ 70 Hz)": ", ".join(map(str, g)),
                    "ridge (LMP+HG)": ", ".join(map(str, r)),
                    "shared": len(set(g) & set(r)),
                }
            )
    return pd.DataFrame(rows).set_index(["subject", "finger"])


def moving_finger(s, rows, thresh=1.0):
    """Class of each bin: 0 = rest, 1–5 = the most flexed finger (thumb … little).

    1. z-score each finger's flexion with the training recording's mean and SD.
    2. Take the finger with the largest z; label the bin with it if z > thresh, else rest."""
    Y = ev.targets(s, "train")
    z = ((Y - Y.mean(0)) / Y.std(0))[rows]
    return np.where(z.max(1) > thresh, z.argmax(1) + 1, 0)


def hidden_states(dec, X, rows, batch=500):
    """The GRU's hidden state at the last bin of each row's window: what its output layer reads.

    1. Scale X and cut each row's causal window, as NetDecoder does.
    2. Run the front end and the GRU; keep the state at the window's last bin. Returns (rows, hidden)."""
    Xt, out = dec._scale(X), []
    with torch.no_grad():
        for i in range(0, len(rows), batch):
            h, _ = dec.model.gru(dec.model.front(dec._windows(Xt, rows[i : i + batch])))
            out.append(h[:, -1].numpy())
    return np.concatenate(out)


def ridge_input(s, rows):
    """The 13-bin LMP+HG design ridge reads (02), scaled with fit-row statistics, at the given rows."""
    tr, _ = lin.feature_sets(ev.load_features(s, "binned"))["LMP+HG"]
    fit, _ = ev.train_val_split(len(tr[0]))
    return lin.RidgeDecoder().fit_scalers(tr, fit).design(tr)[rows]


def zscore(Z):
    """z-score each column (dimension) over the rows given."""
    return (Z - Z.mean(0)) / (Z.std(0) + 1e-8)


def sliced_wasserstein(A, B, U):
    """Sliced Wasserstein distance between point clouds A and B: the mean 1-D Wasserstein distance of their
    projections on the unit directions in the columns of U."""
    return np.mean([wasserstein_distance(a, b) for a, b in zip((A @ U).T, (B @ U).T)])


def pair_distances(Z, lab, U, rng, max_per_class=300):
    """Sliced Wasserstein distance between every pair of classes, on at most max_per_class bins per class."""
    keep = [rng.permutation(np.flatnonzero(lab == k))[:max_per_class] for k in range(len(CLASSES))]
    D = np.full((len(CLASSES), len(CLASSES)), np.nan)
    for a in range(len(CLASSES)):
        for b in range(a + 1, len(CLASSES)):
            D[a, b] = D[b, a] = sliced_wasserstein(Z[keep[a]], Z[keep[b]], U)
    return D


def separation(Z, lab, n_proj=100, n_shift=20, min_shift=250, seed=0):
    """Pairwise class separation relative to chance, as a (class × class) DataFrame.

    1. z-score each dimension and draw n_proj random unit directions, shared by every pair.
    2. Observed: pair_distances with the true labels.
    3. Chance: pair_distances with the label sequence rolled in time by a random shift of at least min_shift
       bins (10 s), n_shift times, as in ev.chance_r. Class sizes and runs are kept.
    4. Return observed / mean chance: 1 = no farther apart than chance."""
    rng = np.random.default_rng(seed)
    Z = zscore(Z)
    U = rng.standard_normal((Z.shape[1], n_proj))
    U /= np.linalg.norm(U, axis=0)
    observed = pair_distances(Z, lab, U, rng)
    chance = np.mean(
        [
            pair_distances(Z, np.roll(lab, rng.integers(min_shift, len(lab) - min_shift)), U, rng)
            for _ in range(n_shift)
        ],
        axis=0,
    )
    return pd.DataFrame(observed / chance, CLASSES, CLASSES)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rebuilt",
        action="store_true",
        help="Use the checkpoints, predictions and selected penalties from stages 02 and 03.",
    )
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    output = ev.RESULTS_DIR / "tables"
    output.mkdir(parents=True, exist_ok=True)
    model_dir = ev.RESULTS_DIR / "models" if args.rebuilt else ev.ROOT / "checkpoints"
    penalties = {1: 1e4, 2: 1e5, 3: 1e4}
    if args.rebuilt:
        runs = ev.load_runs().query(
            "notebook == '02_linear_decoders' and decoder == 'ridge' and split == 'val' and features == 'LMP+HG'"
        )
        penalties = {r.subject: float(r.notes.removeprefix("alpha=")) for r in runs.itertuples()}
    profiles, distances, agreement, channels = [], [], [], []
    wave_maps, weights = {}, {}
    for subject in SUBJECTS:
        print(f"Analysing subject {subject}", flush=True)
        features = ev.load_features(subject, "binned")
        train, test = lin.feature_sets(features)["LMP+HG"]
        y = ev.targets(subject, "train")
        alpha = penalties[subject]
        ridge = lin.RidgeDecoder(alphas=(alpha,)).fit(train, y, np.arange(len(y)))
        if args.rebuilt:
            expected = ev.load_prediction(ev.run_id(subject, "LMP+HG", "ridge", "test"))["y_pred"]
        else:
            with np.load(ev.ROOT / "report" / "inputs" / f"sub{subject}.npz") as data:
                expected = data["ridge_offline"]
        np.testing.assert_allclose(ridge.predict(test), expected, atol=2e-5, rtol=0)
        w = ridge.w[alpha].reshape(ev.HISTORY, 2, train[1].shape[1], 5)
        weights[subject] = w
        importance = np.abs(w[:, 1, :, :][:, :, ev.SCORED]).sum(axis=(0, 2))
        top = np.argsort(-importance, kind="stable")[:2]
        for idx in top:
            channels.append(
                dict(
                    subject=subject,
                    column=idx,
                    electrode=features["good"][idx],
                    mean=ridge.scalers[1].m[idx],
                    sd=ridge.scalers[1].s[idx],
                )
            )
        rows = analysis_rows(subject)
        for name, X in [("Wavelet30", features["wav_train"]), ("LMP+HG", np.stack(train, axis=-1))]:
            decoder = nw.NetDecoder.load(
                model_dir / f"final_sub{subject}_{name}_gru_seed0.pt", device=torch.device("cpu")
            )
            decoder.model.eval()
            sal, error = saliency(decoder, X, rows[::8])
            print(f"  {name} integrated gradients completeness error {error:.3%}", flush=True)
            sal = sal.reshape(len(SCORED), decoder.cfg["window"], *X.shape[1:])
            if name == "Wavelet30":
                wave_maps[subject] = sal
                m = sal.mean(0)
                for axis, positions, values in [
                    ("frequency", lin.WAV_FREQS, m.sum((0, 1))),
                    ("lag", np.arange(len(m)) * ev.BIN, m.sum((1, 2))[::-1]),
                ]:
                    for pos, share in zip(positions, values / values.sum()):
                        profiles.append(dict(subject=subject, axis=axis, position=pos, share=share))
            else:
                by_channel = sal.sum(1)
                imp = np.abs(w).sum(0)
                for c, j in enumerate(ev.SCORED):
                    for k, feature in enumerate(FEATS):
                        agreement.append(
                            dict(
                                subject=subject,
                                finger=ev.FINGERS[j],
                                feature=feature,
                                spearman=spearmanr(imp[k, :, j], by_channel[c, :, k]).statistic,
                                ridge_weight_share=imp[k, :, j].sum() / imp[:, :, j].sum(),
                            )
                        )
                labels = moving_finger(subject, rows)
                for space, array in [
                    ("input (ridge design)", ridge_input(subject, rows)),
                    ("GRU hidden state", hidden_states(decoder, X, rows)),
                ]:
                    matrix = separation(array, labels)
                    long = (
                        matrix.rename_axis(index="class_a", columns="class_b")
                        .stack()
                        .rename("ratio")
                        .reset_index()
                    )
                    distances.append(long.assign(subject=subject, space=space))
    pd.DataFrame(profiles).to_csv(output / "saliency_profiles.csv", index=False)
    pd.concat(distances).to_csv(output / "separation.csv", index=False)
    pd.DataFrame(agreement).to_csv(output / "electrode_agreement.csv", index=False)
    top_electrode_overlap(wave_maps, weights).to_csv(output / "electrode_overlap.csv")
    pd.DataFrame(channels).to_csv(output / "example_electrodes.csv", index=False)


if __name__ == "__main__":
    main()
