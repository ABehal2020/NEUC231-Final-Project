"""Compare the MLP, FingerFlex, CNN + Transformer and GRU. Select inputs and model settings on validation, then evaluate the selected models on the held-out recording."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from finger_flexion import evaluation as ev  # split, metrics, chance level, run log (see 00)
from finger_flexion import (
    networks as nw,  # inputs, windows, architectures, NetDecoder (shared with 05, 07 and 08)
)

NB = "03_neural_decoders"  # ev.log_run writes to outputs/runs/<NB>.csv
MODEL_DIR = (
    ev.RESULTS_DIR / "models"
)  # trained networks (git-ignored); 05, 07 and 08 load them from here
SEARCH_CSV = ev.RESULTS_DIR / "tables" / "03_search.csv"
RERUN = False  # True: retrain even when a saved model exists

SUBJECTS, SEEDS = (1, 2, 3), (0, 1, 2)
N_TRIALS, SEARCH_EPOCHS, SEARCH_PATIENCE = 8, 40, 6  # random-search budget per architecture
EPOCHS, PATIENCE = 100, 10  # final training
MODEL_DIR.mkdir(parents=True, exist_ok=True)
SEARCH_CSV.parent.mkdir(parents=True, exist_ok=True)
print("device:", nw.DEVICE)

_inputs = {}


def data(s, inp):
    """(train, test) arrays for subject s and one input, loaded once."""
    if (s, inp) not in _inputs:
        _inputs[(s, inp)] = nw.load_input(s, inp)
    return _inputs[(s, inp)]


def split(s):
    """Training targets (bins, 5) and the fit / validation rows from 00."""
    Y = ev.targets(s, "train")
    return (Y, *ev.train_val_split(len(Y)))


# Architectures

TRAIN_DEFAULTS = dict(lr=1e-3, wd=1e-3, lam=0.5, batch=128)
DEFAULTS = {
    "mlp": dict(window=25, d=32, hidden=256, p=0.3, **TRAIN_DEFAULTS),
    "fingerflex": dict(window=64, d=32, p=0.1, **TRAIN_DEFAULTS),
    "gru": dict(window=50, d=64, hidden=128, layers=2, p=0.2, **TRAIN_DEFAULTS),
    "cnn+transformer": dict(window=50, d=64, layers=2, p=0.2, **TRAIN_DEFAULTS),
}
# Training scheme


def train(s, arch, inp, cfg, seed=0, tag="final", epochs=EPOCHS, patience=PATIENCE, save=True):
    """Train one network on subject s's fit rows with early stopping on its validation rows, or load it.

    1. File: outputs/models/<tag>_sub<s>_<input>_<arch>_seed<seed>.pt.
    2. If it exists with the same config and RERUN is False, load it (a re-run re-scores, it does not retrain).
    3. Otherwise train with NetDecoder.fit and save it.
    Returns the NetDecoder (with .history, .best_epoch, .fit_s, .n_params)."""
    path = MODEL_DIR / f"{tag}_sub{s}_{inp}_{arch}_seed{seed}.pt"
    if save and path.exists() and not RERUN:
        dec = nw.NetDecoder.load(path)
        if dec.cfg == cfg:
            return dec
    Xtr, _ = data(s, inp)
    Y, fit, val = split(s)
    dec = nw.NetDecoder(arch, inp, cfg, seed).fit(
        Xtr, Y, fit, val, epochs=epochs, patience=patience
    )
    if nw.DEVICE.type == "mps":
        torch.mps.empty_cache()
    if save:
        dec.save(path)
    return dec


# Input screen

SCREEN_INPUTS = ("Wavelet30", "HG", "LMP+HG")
t0 = time.time()
rows = []
for arch, cfg in DEFAULTS.items():
    for inp in SCREEN_INPUTS:
        for s in SUBJECTS:
            dec = train(
                s, arch, inp, cfg, tag="screen", epochs=SEARCH_EPOCHS, patience=SEARCH_PATIENCE
            )
            rows.append(
                dict(
                    arch=arch,
                    input=inp,
                    subject=s,
                    val_r=max(dec.history["val_r"]),
                    best_epoch=dec.best_epoch,
                )
            )
screen = pd.DataFrame(rows)
print(f"input screen: {len(screen)} trainings, {(time.time() - t0) / 60:.0f} min this run")

t = screen.pivot_table(index="arch", columns="input", values="val_r").reindex(
    columns=list(SCREEN_INPUTS)
)  # mean over subjects
t.loc["mean"] = t.mean()
t.loc["median best epoch"] = screen.groupby("input").best_epoch.median()
print("Best input on this validation run:", t.loc["mean"].idxmax())
MAIN = "LMP+HG"  # Input selected in the reported experiment.

# Search


def search(arch, inp):
    """Random search for one architecture and input on every subject's validation rows.

    1. Draw N_TRIALS configs with nw.sample_configs (FingerFlex's first is its reference settings).
    2. Train each on every subject with the short budget and record its best validation r.
    3. Append each result to tables/03_search.csv as it finishes, so an interrupted search resumes.
    Returns this architecture's rows."""
    configs = nw.sample_configs(arch, N_TRIALS)
    done = (
        pd.read_csv(SEARCH_CSV)
        if SEARCH_CSV.exists()
        else pd.DataFrame(columns=["arch", "input", "trial", "subject", "cfg"])
    )
    mine = (done.arch == arch) & (done.input == inp)
    done = done[
        ~mine | done.cfg.isin([json.dumps(c) for c in configs])
    ]  # drop rows from an older search space
    for i, cfg in enumerate(configs):
        for s in SUBJECTS:
            key = (
                (done.arch == arch)
                & (done.input == inp)
                & (done.trial == i)
                & (done.subject == s)
                & (done.cfg == json.dumps(cfg))
            )
            if key.any():
                continue
            dec = train(
                s,
                arch,
                inp,
                cfg,
                tag="search",
                epochs=SEARCH_EPOCHS,
                patience=SEARCH_PATIENCE,
                save=False,
            )
            row = dict(
                arch=arch,
                input=inp,
                trial=i,
                subject=s,
                val_r=max(dec.history["val_r"]),
                best_epoch=dec.best_epoch,
                n_params=dec.n_params,
                fit_s=round(dec.fit_s, 1),
                cfg=json.dumps(cfg),
            )
            done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
            done.to_csv(SEARCH_CSV, index=False)
    done.to_csv(SEARCH_CSV, index=False)
    return done[(done.arch == arch) & (done.input == inp) & done.subject.isin(SUBJECTS)]


t0 = time.time()
trials = pd.concat([search(arch, MAIN) for arch in nw.ARCHS], ignore_index=True)
print(f"search: {len(trials)} trainings, {(time.time() - t0) / 60:.0f} min this run")
mean_r = trials.groupby(["arch", "cfg"]).val_r.mean().reset_index()
BEST = {
    arch: json.loads(g.loc[g.val_r.idxmax(), "cfg"])
    for arch, g in mean_r.groupby("arch", sort=False)
}

# Exp 2: architectures on the test set


def evaluate(s, arch, inp, cfg, decoder, seeds=SEEDS, **kw):
    """Train (or load) one network per seed, log seed 0, and return every seed's scores.

    1. For each seed: train, then predict the training recording (for its validation rows) and the test recording.
    2. Log seed 0's validation and test predictions with ev.log_run (ms_per_bin: batch prediction time per bin).
    3. Record every seed's test r in the notes, so the spread is in the run log too.
    Returns one row per seed."""
    Xtr, Xte = data(s, inp)
    Y, fit, val = split(s)
    y_test = ev.targets(s, "test")
    out = []
    for seed in seeds:
        dec = train(s, arch, inp, cfg, seed, **kw)
        t0 = time.time()
        P_test = dec.predict(Xte)
        ms = 1000 * (time.time() - t0) / len(P_test)
        P_val = dec.predict(Xtr)[val]
        sc = ev.score(y_test, P_test)
        out.append(
            dict(
                subject=s,
                decoder=decoder,
                input=inp,
                seed=seed,
                val_r=ev.score(Y[val], P_val)["r"],
                test_r=sc["r"],
                test_r2=sc["r2"],
                dec=dec,
                P_val=P_val,
                P_test=P_test,
                ms=ms,
            )
        )
    d0 = out[0]
    notes = (
        "test r by seed "
        + "/".join(f"{o['test_r']:.3f}" for o in out)
        + f"; best epoch {d0['dec'].best_epoch}; "
        + json.dumps(cfg)
    )
    common = dict(notebook=NB, causal=d0["dec"].causal, n_params=d0["dec"].n_params, notes=notes)
    ev.log_run(s, inp, decoder, "val", d0["P_val"], **common)
    ev.log_run(
        s,
        inp,
        decoder,
        "test",
        d0["P_test"],
        fit_s=round(d0["dec"].fit_s, 1),
        ms_per_bin=d0["ms"],
        **common,
    )
    return pd.DataFrame(
        [{k: v for k, v in o.items() if k not in ("dec", "P_val", "P_test")} for o in out]
    )


t0 = time.time()
seeds = []
for arch, cfg in BEST.items():
    for s in SUBJECTS:
        seeds.append(evaluate(s, arch, MAIN, cfg, arch))
seeds = pd.concat(seeds, ignore_index=True)
print(f"architectures: {(time.time() - t0) / 60:.0f} min this run")

# Exp 1: inputs

print("Best architecture on this validation run:", seeds.groupby("decoder").val_r.mean().idxmax())
BEST_ARCH = "gru"  # The report carries the GRU forward into the system comparison.

t0 = time.time()
inputs = [seeds[seeds.decoder == BEST_ARCH]]
for inp in [i for i in nw.INPUTS if i != MAIN]:
    cfg, sd = BEST[BEST_ARCH], SEEDS
    if inp == "raw1khz":
        cfg, sd = (
            dict(cfg, window=64 if BEST_ARCH == "fingerflex" else min(cfg["window"], 25)),
            SEEDS[:1],
        )
    for s in SUBJECTS:
        inputs.append(evaluate(s, BEST_ARCH, inp, cfg, BEST_ARCH, seeds=sd))
inputs = pd.concat(inputs, ignore_index=True)
print(f"inputs: {(time.time() - t0) / 60:.0f} min this run")

# Loss ablation

lam = BEST[BEST_ARCH]["lam"]
lam_alt = 0.0 if lam > 0 else 0.5
alt_name = f"{BEST_ARCH}-lam{lam_alt:g}"
ablation = pd.concat(
    [
        evaluate(s, BEST_ARCH, MAIN, dict(BEST[BEST_ARCH], lam=lam_alt), alt_name, tag="lam")
        for s in SUBJECTS
    ]
)
both = pd.concat([seeds[seeds.decoder == BEST_ARCH], ablation])
both["λ"] = np.where(both.decoder == alt_name, lam_alt, lam)

# Diagnostic: what causality costs

ref = dict(nw.FINGERFLEX_REFERENCE)
diag = pd.concat(
    [
        evaluate(s, "fingerflex", MAIN, ref, "fingerflex-refcfg", tag="ref", patience=15)
        for s in SUBJECTS
    ]
    + [
        evaluate(
            s,
            "fingerflex",
            MAIN,
            dict(ref, readout="all"),
            "fingerflex-offline",
            tag="offline",
            patience=15,
        )
        for s in SUBJECTS
    ],
    ignore_index=True,
)
diag["part"] = f"readout (FingerFlex, {MAIN})"
diag["variant"] = np.where(diag.decoder == "fingerflex-offline", "non-causal", "causal")
filt = inputs[inputs.input.isin(["HG", "HG-causal"])].copy()
filt["part"] = f"filters ({BEST_ARCH}, HG)"
filt["variant"] = np.where(filt.input == "HG", "non-causal", "causal")

t = pd.concat([diag, filt]).groupby(["part", "variant", "subject"]).test_r.mean().unstack("subject")
t.columns = [f"sub{c}" for c in t.columns]
t["mean r"] = t.mean(axis=1)
for part in t.index.get_level_values("part").unique():
    print(
        f"{part}: non-causal − causal = {t.loc[(part, 'non-causal'), 'mean r'] - t.loc[(part, 'causal'), 'mean r']:+.3f} test r"
    )
