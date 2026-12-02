"""Pretrain a GRU on two participants and vary the amount of training data available for the third. Compare a frozen core, fine-tuning, training from scratch and ridge."""

import copy
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from finger_flexion import evaluation as ev  # split, metrics, chance level, run log (see 00)
from finger_flexion import linear as lin  # feature sets + ridge decoder (02)
from finger_flexion import networks as nw  # inputs, windows, front end, loss (03)

NB = "05_cross_subject"  # ev.log_run writes to outputs/runs/<NB>.csv
MODEL_DIR = ev.RESULTS_DIR / "models"  # trained models are cached here (git-ignored)
TABLE_DIR = ev.RESULTS_DIR / "tables"
DEV = nw.DEVICE
SUBJECTS = (1, 2, 3)
INPUT = "LMP+HG"  # 03's main input
N_SECONDS = (10, 30, 60, 120, 320)  # new-subject training data; 320 s = all of its fit rows
SEEDS = (0, 1, 2)
MIN_BATCHES = 10  # an epoch has at least 10 batches, so 10 s of data still trains
RERUN = False  # True: retrain even when a cached model exists

# 03's GRU settings, from its run log (chosen by 03's search on validation data)
gru03 = ev.load_runs().query(
    'notebook == "03_neural_decoders" and decoder == "gru" and features == @INPUT '
    'and split == "test"'
)
CFG = json.loads(gru03.notes.iloc[0][gru03.notes.iloc[0].index("{") :])
print("device:", DEV, "| 03 GRU settings:", CFG)

# Aligning subjects


class TransferGRU(nn.Module):
    """03's GRU with one input layer per subject.

    fronts[s]: subject s's input layer, (window, inputs of s) → (window, 64).
    gru, head: the shared core, (window, 64) → 5 finger positions at the window's last bin."""

    def __init__(self, dims):
        super().__init__()
        self.fronts = nn.ModuleDict(
            {str(s): nw.Frontend(D, CFG["d"], CFG["p"]) for s, D in dims.items()}
        )
        self.gru = nn.GRU(CFG["d"], CFG["hidden"], CFG["layers"], batch_first=True)
        self.head = nn.Linear(CFG["hidden"], 5)

    def forward(self, x, s):
        h, _ = self.gru(self.fronts[str(s)](x))
        return self.head(h[:, -1])

    def core_state(self):
        """The shared core's weights (everything but the input layers)."""
        return {
            k: v.detach().clone()
            for k, v in self.state_dict().items()
            if not k.startswith("fronts")
        }


class SubjectData:
    """One subject's windows, scaled with statistics from its training rows only."""

    def __init__(self, s, rows):
        X_tr, X_te = nw.load_input(s, INPUT)
        self.s, self.Y = s, ev.targets(s, "train")
        self.rows = np.asarray(rows)
        self.rows = self.rows[self.rows >= CFG["window"] - 1]  # rows with a full window
        _, self.val = ev.train_val_split(len(self.Y))
        sc = ev.TrainScaler().fit(X_tr.reshape(len(X_tr), -1), self.rows)
        self.X = torch.from_numpy(sc.transform(X_tr.reshape(len(X_tr), -1))).to(DEV)
        self.X_test = torch.from_numpy(sc.transform(X_te.reshape(len(X_te), -1))).to(DEV)
        self.y_m, self.y_s = self.Y[self.rows].mean(0), self.Y[self.rows].std(0) + 1e-8
        self.Yz = torch.from_numpy(((self.Y - self.y_m) / self.y_s).astype(np.float32)).to(DEV)
        self.D = self.X.shape[1]

    def windows(self, X, rows):
        return X[torch.from_numpy(nw.window_index(rows, CFG["window"])).to(DEV)]


def fit_rows(s):
    """Subject s's fit rows (00's split)."""
    return ev.train_val_split(len(ev.targets(s, "train")))[0]


def first_seconds(s, n_seconds):
    """The fit rows within the first n_seconds of subject s's training recording."""
    rows = fit_rows(s)
    return rows[rows < n_seconds * 1000 // ev.BIN]


@torch.no_grad()
def predict(model, d, X):
    """Finger positions for every bin of X (subject d.s), in glove units; NaN before the first full window."""
    model.eval()
    rows = np.arange(CFG["window"] - 1, X.shape[0])
    out = [
        model(d.windows(X, rows[i : i + 512]), d.s).cpu().numpy() for i in range(0, len(rows), 512)
    ]
    P = np.full((X.shape[0], 5), np.nan)
    P[rows] = np.concatenate(out)
    return P * d.y_s + d.y_m


def train(model, params, subjects, seed, epochs=100, patience=10):
    """Train `params` on the subjects' rows; keep the weights with the best mean validation r.
    Returns (best validation r, best epoch, seconds)."""
    t0, rng = time.time(), np.random.default_rng(seed)
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(params, lr=CFG["lr"], weight_decay=CFG["wd"])
    B, best, best_state, bad, best_ep = CFG["batch"], -np.inf, None, 0, 0
    for ep in range(epochs):
        model.train()
        batches = []
        for d in subjects:
            n = max(len(d.rows), MIN_BATCHES * B)
            order = rng.choice(d.rows, n) if len(d.rows) < n else rng.permutation(d.rows)
            batches += [(d, order[i : i + B]) for i in range(0, n, B)]
        for j in rng.permutation(len(batches)):
            d, rows = batches[j]
            y = d.Yz[torch.from_numpy(rows).to(DEV)]
            loss = nw.mse_corr_loss(model(d.windows(d.X, rows), d.s), y, CFG["lam"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        r = np.mean([ev.score(d.Y[d.val], predict(model, d, d.X)[d.val])["r"] for d in subjects])
        if r > best + 1e-4:
            best, bad, best_ep, best_state = r, 0, ep + 1, copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return best, best_ep, time.time() - t0


def cached(path, make):
    """Load a trained model's state from `path`, or train it with make() → (model, info) and save it."""
    if path.exists() and not RERUN:
        return torch.load(path, map_location="cpu", weights_only=False)
    model, info = make()
    saved = dict(state={k: v.cpu() for k, v in model.state_dict().items()}, **info)
    torch.save(saved, path)
    return saved


# Leave one subject out


def pretrain(target, seed):
    """Shared core + input layers on the two subjects other than `target`."""

    def make():
        subjects = [SubjectData(s, fit_rows(s)) for s in SUBJECTS if s != target]
        model = TransferGRU({d.s: d.D for d in subjects}).to(DEV)
        val_r, ep, sec = train(model, list(model.parameters()), subjects, seed)
        test_r = {
            d.s: ev.score(ev.targets(d.s, "test"), predict(model, d, d.X_test))["r"]
            for d in subjects
        }
        return model, dict(val_r=val_r, epoch=ep, fit_s=sec, test_r=test_r)

    return cached(MODEL_DIR / f"xsub_t{target}_pretrain_seed{seed}.pt", make)


def new_input_layer(d, core, seed, tag):
    """A new input layer for subject d, trained on top of `core`, which stays frozen."""

    def make():
        model = TransferGRU({d.s: d.D}).to(DEV)
        model.load_state_dict(core, strict=False)
        for p in [*model.gru.parameters(), *model.head.parameters()]:
            p.requires_grad_(False)
        val_r, ep, sec = train(model, list(model.fronts.parameters()), [d], seed)
        return model, dict(val_r=val_r, epoch=ep, fit_s=sec)

    return cached(MODEL_DIR / f"xsub_t{d.s}_{tag}_seed{seed}.pt", make)


def fine_tune(d, frozen, seed, tag):
    """Continue from a frozen-core transfer model with every parameter free."""

    def make():
        model = TransferGRU({d.s: d.D}).to(DEV)
        model.load_state_dict(frozen["state"])
        val_r, ep, sec = train(model, list(model.parameters()), [d], seed)
        return model, dict(val_r=val_r, epoch=frozen["epoch"] + ep, fit_s=frozen["fit_s"] + sec)

    return cached(MODEL_DIR / f"xsub_t{d.s}_{tag}_seed{seed}.pt", make)


def scratch(d, seed, tag):
    def make():
        model = TransferGRU({d.s: d.D}).to(DEV)
        val_r, ep, sec = train(model, list(model.parameters()), [d], seed)
        return model, dict(val_r=val_r, epoch=ep, fit_s=sec)

    return cached(MODEL_DIR / f"xsub_t{d.s}_{tag}_seed{seed}.pt", make)


def test_prediction(saved, d):
    model = TransferGRU({d.s: d.D}).to(DEV)
    model.load_state_dict(
        {
            k: v
            for k, v in saved["state"].items()
            if not k.startswith("fronts") or k.startswith(f"fronts.{d.s}.")
        }
    )
    return predict(model, d, d.X_test)


rows, PRED, PRE = [], {}, {}
t_start = time.time()
for target in SUBJECTS:
    Y_test = ev.targets(target, "test")
    for seed in SEEDS:
        pre = PRE[(target, seed)] = pretrain(target, seed)
        core = {k: v.to(DEV) for k, v in pre["state"].items() if not k.startswith("fronts")}
        d_full = SubjectData(target, fit_rows(target))
        own = scratch(d_full, seed, "scratch-320s")  # also the 320-s scratch run
        own_core = {k: v.to(DEV) for k, v in own["state"].items() if not k.startswith("fronts")}
        for N in N_SECONDS:
            d = SubjectData(target, first_seconds(target, N))
            frozen = new_input_layer(d, core, seed, f"frozen-{N}s")
            runs_n = {
                "transfer-frozen": frozen,
                "transfer-tuned": fine_tune(d, frozen, seed, f"tuned-{N}s"),
                "scratch": own if N == 320 else scratch(d, seed, f"scratch-{N}s"),
                "own-core": new_input_layer(d, own_core, seed, f"owncore-{N}s"),
            }
            for cond, saved in runs_n.items():
                P = test_prediction(saved, d)
                PRED[(target, cond, N, seed)] = P
                rows.append(
                    dict(
                        target=target,
                        seed=seed,
                        condition=cond,
                        seconds=N,
                        val_r=saved["val_r"],
                        r=ev.score(Y_test, P)["r"],
                        epoch=saved["epoch"],
                        fit_s=saved["fit_s"],
                    )
                )
        if DEV.type == "mps":
            torch.mps.empty_cache()
    print(f"target {target} done, {(time.time() - t_start) / 60:.0f} min so far")

# ridge: deterministic, one run per target and N
F_sets = {s: lin.feature_sets(ev.load_features(s, "binned"))[INPUT] for s in SUBJECTS}
for target in SUBJECTS:
    train_arrays, test_arrays = F_sets[target]
    Y = ev.targets(target, "train")
    _, val = ev.train_val_split(len(Y))
    for N in N_SECONDS:
        dec = lin.RidgeDecoder().fit(train_arrays, Y, first_seconds(target, N))
        alpha = max(
            dec.alphas, key=lambda a: ev.score(Y[val], dec.predict(train_arrays, a)[val])["r2"]
        )
        P = dec.predict(test_arrays, alpha)
        for seed in SEEDS:
            PRED[(target, "ridge", N, seed)] = P
            rows.append(
                dict(
                    target=target,
                    seed=seed,
                    condition="ridge",
                    seconds=N,
                    alpha=alpha,
                    val_r=ev.score(Y[val], dec.predict(train_arrays, alpha)[val])["r"],
                    r=ev.score(ev.targets(target, "test"), P)["r"],
                )
            )
res = pd.DataFrame(rows)
res.to_csv(TABLE_DIR / "05_transfer.csv", index=False)

# log seed 0 of every run, with every seed's test r in the notes (as in 03)
for (target, cond, N), g in res.groupby(["target", "condition", "seconds"]):
    g = g.sort_values("seed")
    note = (
        f"alpha={g.alpha.iloc[0]:g}; first {N} s"
        if cond == "ridge"
        else f"first {N} s; test r by seed {'/'.join(f'{x:.3f}' for x in g.r)}; seed 0 logged"
    )
    ev.log_run(
        target,
        INPUT,
        f"{cond}-{N}s",
        "test",
        PRED[(target, cond, N, 0)],
        notebook=NB,
        causal=False,
        fit_s=None if cond == "ridge" else float(g.fit_s.iloc[0]),
        notes=note,
    )

from finger_flexion.figures.offline import plot_transfer

fig = plot_transfer(res)
ev.FIG_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(ev.FIG_DIR / "05_transfer.png", dpi=150, bbox_inches="tight")
plt.close(fig)
