"""Exercise the fitting and serialization paths on a short excerpt of subject 1's training data."""

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from finger_flexion import evaluation as ev
from finger_flexion.linear import RidgeDecoder
from finger_flexion.networks import NetDecoder, resolve_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda", "auto"), default="cpu")
    args = parser.parse_args()
    device = resolve_device(args.device)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    raw, glove, _ = ev.load_subject(1)
    # Use 16 seconds and eight channels. The waveforms exercise the code; their scores are not estimates of accuracy.
    x = ev.binmean(raw[:16_000, :8]).astype(np.float32)
    y = ev.binmean(glove[:16_000]).astype(np.float32)
    del raw, glove
    fit, val = ev.train_val_split(len(x))
    ridge = RidgeDecoder(alphas=(100,), history=4).fit([x], y, fit)
    assert np.isfinite(ridge.predict([x])[val]).all()
    print("ridge: finite predictions on validation")
    with TemporaryDirectory() as tmp:
        for arch in ("mlp", "gru", "fingerflex", "cnn+transformer"):
            config = dict(
                window=64 if arch == "fingerflex" else 8,
                d=8,
                hidden=8,
                layers=1,
                p=0.1,
                lr=0.001,
                wd=0.001,
                batch=32,
                lam=0.5,
            )
            model = NetDecoder(arch, "LMP", config, seed=0, device=device)
            model.fit(x, y, fit, val, epochs=2)
            prediction = model.predict(x)[val]
            assert np.isfinite(prediction).all() and np.isfinite(model.history["loss"]).all()
            path = Path(tmp) / f"{arch}.pt"
            model.save(path)
            restored = NetDecoder.load(path, device=device)
            np.testing.assert_allclose(restored.predict(x)[val], prediction, rtol=1e-5, atol=1e-5)
            print(f"{arch}: two epochs and checkpoint round trip on {device}")


if __name__ == "__main__":
    main()
