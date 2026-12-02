"""Recreate the NEUC231 figures and tables from the recorded experiments."""

import numpy as np
import pandas as pd

from . import evaluation as ev
from .figures import hand, interpretation, latency, offline
from .examples import recordings, rank, plot_examples

DATA = ev.ROOT / "report" / "data"
SEEDS = ["r_seed0", "r_seed1", "r_seed2"]
MODELS = ["ols", "kalman", "ridge", "mlp", "cnn+transformer", "fingerflex", "gru"]
INPUTS = ["LMP", "HG", "LMP+HG", "HG-causal", "Wavelet", "raw1khz"]


def read(name, directory=DATA):
    return pd.read_csv(directory / f"{name}.csv")


def accuracy_table(directory=DATA):
    """Mean of subject means. The raw-voltage GRU has one seed, the other networks three."""
    runs = read("accuracy", directory)
    runs = runs[runs.decoder.isin(MODELS)].copy()
    runs["test_r"] = runs[SEEDS].mean(axis=1).fillna(runs.r)
    runs["features"] = runs.features.replace({"Wavelet30": "Wavelet"})
    return runs.pivot_table(index="decoder", columns="features", values="test_r").reindex(
        index=MODELS, columns=INPUTS
    )


def systems_table(directory=DATA):
    """Rows follow the deployment table. Each subject contributes equally to task outcomes."""
    models = ["ridge", "gru"]
    accuracy = (
        read("accuracy", directory)
        .query("features == 'HG-causal'")
        .groupby("decoder")
        .mean(numeric_only=True)
    )
    task = read("task", directory).query("latency_ms == 0").groupby("hand").mean(numeric_only=True)
    delay = read("filter_banks", directory).set_index("design")["filter delay (ms)"]
    med = read("timing", directory).set_index("stage").median_ms
    size = (
        read("compute", directory)
        .query("features == 'HG-causal'")
        .groupby("decoder")
        .param_kb.mean()
    )
    stress = read("robustness", directory).query("features == 'HG-causal'")
    rows = {
        "Test r (seed 0)": accuracy.r,
        "Test R² (seed 0)": accuracy.r2,
        "Task success (%)": 100 * task.success,
        "Time to target (s)": task.time_to_target_s,
        "Filter delay, 8 bands (ms)": dict.fromkeys(models, delay["8 bands, order 4 (01)"]),
        "Filter delay, 2 bands (ms)": {"ridge": delay["2 bands, order 4"]},
        "Median streaming step (ms)": {"ridge": med["ridge loop"], "gru": med["GRU loop"]},
        "Weights (KiB)": size,
        "Test r, 20 electrodes lost": stress.query("lost == 20").groupby("decoder").r.mean(),
        "Test r, 20 dB SNR": stress.query("snr_db == 20").groupby("decoder").r.mean(),
    }
    return pd.DataFrame(rows).reindex(models).T.rename_axis("measure")


def figures(directory=DATA, *, rebuilt=False):
    """Yield the ten full source figures in NEUC231 manuscript order."""
    timing = read("timing", directory).set_index("stage").median_ms
    task = read("task", directory)
    success = task.query("latency_ms == 0").groupby("hand").success.mean()
    yield "07_system", hand.plot_system(timing, timing["actuator"], success)

    runs = read("accuracy", directory)
    test = runs.query("features == 'LMP+HG' and decoder in ['ridge', 'gru']").copy()
    test["r_seeds"] = [
        row[SEEDS].dropna().to_numpy(float) if row.decoder == "gru" else np.array([row.r])
        for _, row in test.iterrows()
    ]
    baseline = runs.query("decoder == 'train-mean'").set_index("subject")
    yield "04_comparison", offline.plot_grid(test, baseline)
    yield "04_gain_offset", offline.plot_gain_offset(read("gain_offset", directory))
    traces = recordings(rebuilt=rebuilt)
    _, selected = rank(traces)
    yield "examples", plot_examples("GRU", selected, traces)
    yield "05_transfer", offline.plot_transfer(read("transfer", directory))
    yield (
        "06_saliency_profiles",
        interpretation.plot_saliency_profiles(read("saliency_profiles", directory)),
    )
    yield "06_wasserstein", interpretation.plot_separation(read("separation", directory))
    yield "07_closed_loop", hand.plot_hand(read("hand_window", directory))
    yield "07_task", hand.plot_task(task)
    yield (
        "08_latency",
        latency.plot_latency(
            read("lag", directory), read("filter_banks", directory).set_index("design")
        ),
    )
