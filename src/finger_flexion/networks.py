"""Neural decoders for finger flexion.

The convolutional encoder-decoder follows Lomtev, Kovalev and Timchenko
(2022), FingerFlex: Inferring finger trajectories from ECoG signals,
arXiv:2211.01960. Each causal prediction reads the last bin of its window.
"""

from __future__ import annotations

import os
import time

import numpy as np
import torch
from torch import nn

from . import evaluation as ev


def resolve_device(name="auto"):
    """Select a PyTorch backend, failing early if an explicitly requested accelerator is absent."""
    if name == "auto":
        name = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
    if name not in ("cpu", "mps", "cuda"):
        raise ValueError(f"Unknown device {name!r}. Use auto, cpu, mps or cuda.")
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable on this machine.")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable on this machine.")
    return torch.device(name)


DEVICE = resolve_device(os.environ.get("FLEXION_DEVICE", "auto"))


# ── 1 · Inputs ────────────────────────────────────────────────────────────────
INPUTS = ("Wavelet30", "HG", "LMP+HG", "HG-causal", "raw1khz")
CAUSAL_INPUTS = {
    "HG-causal"
}  # every other input uses a zero-phase filter in 01, so it sees a little future


def load_input(s: int, name: str) -> tuple[np.ndarray, np.ndarray]:
    """(train, test) arrays for one input, unscaled.

    1. Binned inputs have shape (bins, electrodes, bands): 'Wavelet30' is the full 30-frequency scalogram
       (ridge in 02 used its 6-band average), 'HG', 'LMP+HG' and 'HG-causal' match 02's feature sets.
    2. 'raw1khz' is the referenced 1-kHz voltage, shape (samples, electrodes), 40 samples per bin."""
    if name == "raw1khz":
        F = ev.load_features(s, "raw1khz")
        return F["raw_train"], F["raw_test"]
    F = ev.load_features(s, "binned")
    pick = {
        "Wavelet30": lambda sp: F[f"wav_{sp}"],
        "HG": lambda sp: F[f"hg_{sp}"][..., None],
        "LMP+HG": lambda sp: np.stack([F[f"lmp_{sp}"], F[f"hg_{sp}"]], -1),
        "HG-causal": lambda sp: F[f"hg_causal_{sp}"][..., None],
    }[name]
    return pick("train"), pick("test")


# ── 2 · Causal windows ────────────────────────────────────────────────────────
def window_index(rows, window: int, per_bin: int = 1) -> np.ndarray:
    """Sample indices of each row's causal window, shape (len(rows), window · per_bin).

    Row t gets the window · per_bin samples that end with bin t: bins t − window + 1 … t, so nothing after
    t enters. per_bin = 1 for binned features, 40 for the 1-kHz voltage. Rows need t ≥ window − 1."""
    L = window * per_bin
    ends = (np.asarray(rows) + 1) * per_bin
    return ends[:, None] - L + np.arange(L)[None, :]


# ── 3a · FingerFlex blocks (Lomtev et al. 2022) ─────
def mixed_mse_cosine_loss(
    y_hat: torch.Tensor, y_true: torch.Tensor, mse_w: float = 0.5, cos_w: float = 0.5
) -> torch.Tensor:
    mse = torch.nn.functional.mse_loss(y_hat, y_true)
    cos = torch.nn.functional.cosine_similarity(y_hat, y_true, dim=-1, eps=1e-8).mean()
    return (mse_w * mse) + (cos_w * (1.0 - cos))


class ConvBlock(nn.Module):
    """FingerFlex conv block: Conv1d + LayerNorm + GELU + Dropout + MaxPool."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: int,
        stride: int = 1,
        p_drop: float = 0.1,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size=kernel_size, bias=False, padding="same"
        )
        self.norm = nn.LayerNorm(out_channels)
        self.act = nn.GELU()
        self.drop = nn.Dropout(p_drop)
        self.pool = nn.MaxPool1d(kernel_size=stride, stride=stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x)
        h = self.norm(h.transpose(-2, -1)).transpose(-2, -1)
        h = self.act(h)
        h = self.drop(h)
        h = self.pool(h)
        return h


class UpConvBlock(nn.Module):
    """FingerFlex decoder block: ConvBlock then linear upsample."""

    def __init__(
        self,
        *,
        scale: int,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        p_drop: float = 0.1,
    ) -> None:
        super().__init__()
        self.conv_block = ConvBlock(
            in_channels, out_channels, kernel_size=kernel_size, stride=1, p_drop=p_drop
        )
        self.upsample = nn.Upsample(scale_factor=scale, mode="linear", align_corners=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.upsample(self.conv_block(x))


class FingerFlexAutoEncoder(nn.Module):
    """FingerFlex architecture adapted from the original implementation."""

    def __init__(
        self,
        *,
        n_electrodes: int,
        n_freqs: int,
        n_channels_out: int = 5,
        channels: tuple[int, ...] = (32, 32, 64, 64, 128, 128),
        kernel_sizes: tuple[int, ...] = (7, 7, 5, 5, 5),
        strides: tuple[int, ...] = (2, 2, 2, 2, 2),
        p_drop: float = 0.1,
    ) -> None:
        super().__init__()
        if not (len(channels) >= 2 and len(kernel_sizes) == len(strides) == len(channels) - 1):
            raise ValueError("Invalid FingerFlex channel/kernel/stride configuration")

        self.model_depth = len(channels) - 1
        in_features = n_electrodes * n_freqs

        self.spatial_reduce = ConvBlock(
            in_features, channels[0], kernel_size=3, stride=1, p_drop=p_drop
        )
        self.down = nn.ModuleList(
            [
                ConvBlock(
                    channels[i],
                    channels[i + 1],
                    kernel_size=kernel_sizes[i],
                    stride=strides[i],
                    p_drop=p_drop,
                )
                for i in range(self.model_depth)
            ]
        )

        self.up = nn.ModuleList(
            [
                UpConvBlock(
                    scale=strides[i],
                    in_channels=(
                        channels[i + 1] if i == self.model_depth - 1 else channels[i + 1] * 2
                    ),
                    out_channels=channels[i],
                    kernel_size=kernel_sizes[i],
                    p_drop=p_drop,
                )
                for i in range(self.model_depth - 1, -1, -1)
            ]
        )
        self.head = nn.Conv1d(channels[0] * 2, n_channels_out, kernel_size=1, padding="same")

    def forward(self, x_c_f_t: torch.Tensor) -> torch.Tensor:
        if x_c_f_t.ndim != 4:
            raise ValueError("Expected input shape (B, C, F, T)")
        b, c, f, t = x_c_f_t.shape
        x = x_c_f_t.reshape(b, c * f, t)
        x = self.spatial_reduce(x)
        skips: list[torch.Tensor] = []
        for block in self.down:
            skips.append(x)
            x = block(x)
        for i, block in enumerate(self.up):
            x = block(x)
            s = skips[-1 - i]
            m = min(x.shape[-1], s.shape[-1])
            x = torch.cat((x[..., :m], s[..., :m]), dim=1)
        return self.head(x)


# ── 3 · Architectures ─────────────────────────────────────────────────────────
# Every model maps a window (batch, time, features) to the five finger positions at its last bin. All but
# FingerFlex share the same per-bin front end, so they differ only in how they combine time.
class Frontend(nn.Module):
    """Per-bin projection of electrodes × bands to d features: Linear → LayerNorm → GELU → Dropout."""

    def __init__(self, D: int, d: int, p: float):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(D, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(p))

    def forward(self, x):
        return self.net(x)


class MLP(nn.Module):
    """Front end → flatten the window → 2 hidden layers → 5 fingers. No notion of time order."""

    def __init__(self, D, window, d=32, hidden=256, p=0.3):
        super().__init__()
        self.front = Frontend(D, d, p)
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(window * d, hidden),
            nn.GELU(),
            nn.Dropout(p),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(p),
            nn.Linear(hidden, 5),
        )

    def forward(self, x):
        return self.net(self.front(x))


class FingerFlex(nn.Module):
    """FingerFlex's convolutional encoder–decoder (Lomtev et al. 2022), read at the window's last bin.

    1. The window (batch, time, D) becomes FingerFlex's (batch, D, 1, time) input; its first layer reduces
       the D electrode × band inputs to d channels, the encoder halves time 5 times, and the decoder
       upsamples back with skip connections.
    2. readout='last' returns the last bin only, so the prediction uses nothing after t (causal).
       readout='all' returns every bin (batch, time, 5): the offline mode, where a bin's output also
       uses later bins in the window. The window must be a multiple of 32, and at least 64 on Apple GPUs:
       at 32 the deepest layer is 1 bin long, and its weight gradient crashes the Metal driver."""

    def __init__(self, D, window, d=32, p=0.1, readout="last"):
        super().__init__()
        if window % 32:
            raise ValueError("FingerFlex needs a window that is a multiple of 32 bins")
        self.readout = readout
        self.net = FingerFlexAutoEncoder(
            n_electrodes=D,
            n_freqs=1,
            n_channels_out=5,
            channels=(d, d, 2 * d, 2 * d, 4 * d, 4 * d),
            p_drop=p,
        )

    def forward(self, x):
        y = self.net(x.transpose(1, 2).unsqueeze(2))  # (batch, 5, time)
        return y[..., -1] if self.readout == "last" else y.transpose(1, 2)


class GRUDecoder(nn.Module):
    """Front end → GRU over the window's bins → last hidden state → 5 fingers."""

    def __init__(self, D, window, d=64, hidden=128, layers=2, p=0.2):
        super().__init__()
        self.front = Frontend(D, d, p)
        self.gru = nn.GRU(d, hidden, layers, batch_first=True, dropout=p if layers > 1 else 0.0)
        self.head = nn.Linear(hidden, 5)

    def forward(self, x):
        h, _ = self.gru(self.front(x))
        return self.head(h[:, -1])


class CNNTransformer(nn.Module):
    """Front end → temporal convolution → Transformer encoder over the window → last token → 5 fingers."""

    def __init__(self, D, window, d=64, layers=2, heads=4, p=0.2, kernel=5):
        super().__init__()
        self.front = Frontend(D, d, p)
        self.conv = nn.Sequential(nn.Conv1d(d, d, kernel, padding="same"), nn.GELU())
        self.pos = nn.Parameter(torch.randn(1, window, d) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d, heads, 2 * d, p, activation="gelu", batch_first=True, norm_first=True
        )
        self.tf = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 5))

    def forward(self, x):
        h = self.front(x)
        h = self.conv(h.transpose(1, 2)).transpose(1, 2) + self.pos
        return self.head(self.tf(h)[:, -1])


class RawFrontend(nn.Module):
    """Learned filter bank for the 1-kHz voltage, in place of 01's hand-made features.

    1. Per electrode, K learned 51-ms temporal filters → power → log, averaged over each 40-ms bin.
    2. Plus the bin's mean voltage (an LMP the network does not have to learn).
    Turns (batch, window · 40, electrodes) into (batch, window, electrodes · (K + 1)), which then feeds
    any architecture above."""

    def __init__(self, n_elec, K=4, kernel=51, per_bin=ev.BIN):
        super().__init__()
        self.conv = nn.Conv1d(n_elec, n_elec * K, kernel, padding="same", groups=n_elec, bias=False)
        self.pool = nn.AvgPool1d(per_bin, per_bin)
        self.norm = nn.LayerNorm(n_elec * (K + 1))

    def forward(self, x):
        xt = x.transpose(1, 2)  # (batch, electrodes, samples)
        power = torch.log(self.pool(self.conv(xt) ** 2) + 1e-6)  # (batch, electrodes · K, bins)
        return self.norm(torch.cat([power, self.pool(xt)], 1).transpose(1, 2))


class WithRaw(nn.Module):
    """RawFrontend followed by one of the architectures."""

    def __init__(self, front: RawFrontend, body: nn.Module):
        super().__init__()
        self.front, self.body = front, body

    def forward(self, x):
        return self.body(self.front(x))


ARCHS = {"mlp": MLP, "fingerflex": FingerFlex, "gru": GRUDecoder, "cnn+transformer": CNNTransformer}


def build(arch: str, D: int, cfg: dict, n_elec: int | None = None) -> nn.Module:
    """Instantiate an architecture from a config dict; with n_elec, put a RawFrontend in front."""
    keys = {
        "mlp": ("d", "hidden", "p"),
        "fingerflex": ("d", "p", "readout"),
        "gru": ("d", "hidden", "layers", "p"),
        "cnn+transformer": ("d", "layers", "p"),
    }[arch]
    kw = {k: cfg[k] for k in keys if k in cfg}
    if n_elec is None:
        return ARCHS[arch](D, cfg["window"], **kw)
    K = cfg.get("K", 4)
    return WithRaw(RawFrontend(n_elec, K), ARCHS[arch](n_elec * (K + 1), cfg["window"], **kw))


# ── 4 · Loss ──────────────────────────────────────────────────────────────────
def mse_corr_loss(pred: torch.Tensor, y: torch.Tensor, lam: float = 0.5) -> torch.Tensor:
    """MSE plus λ·(1 − mean Pearson r over fingers) on one batch.

    1. MSE between pred and y (both z-scored with training statistics).
    2. Centre pred and y over the batch and compute r per finger.
    3. Return MSE + lam · (1 − mean r). lam = 0 is plain MSE."""
    mse = ((pred - y) ** 2).mean()
    if lam == 0:
        return mse
    pc, yc = pred - pred.mean(0), y - y.mean(0)
    r = (pc * yc).sum(0) / (pc.norm(dim=0) * yc.norm(dim=0) + 1e-8)
    return mse + lam * (1 - r.mean())


# ── 5 · NetDecoder ────────────────────────────────────────────────────────────
class NetDecoder:
    """One network with its scalers, so it can be applied to any recording (test set, another subject,
    a stream), like RidgeDecoder in linear.py.

    cfg keys: window, lr, wd, lam, batch and the architecture's own (d, hidden, layers, p, readout, K).
    readout='all' (FingerFlex only) trains on whole windows with FingerFlex's own MSE + cosine loss and
    predicts the whole recording in one pass: an offline diagnostic, not causal."""

    def __init__(self, arch: str, input_name: str, cfg: dict, seed: int = 0, device=DEVICE):
        self.arch, self.input, self.cfg, self.seed, self.device = (
            arch,
            input_name,
            dict(cfg),
            seed,
            device,
        )
        self.per_bin = ev.BIN if input_name == "raw1khz" else 1
        self.offline = cfg.get("readout") == "all"

    @property
    def causal(self) -> bool:
        return not self.offline and self.input in CAUSAL_INPUTS

    # 5.1 scaling
    def _scale(self, X: np.ndarray) -> torch.Tensor:
        Z = self.xs.transform(X.reshape(X.shape[0], -1))
        return torch.from_numpy(Z).to(self.device)

    def _sample_rows(self, rows):
        """Rows of X that belong to the given bins (all their samples for the 1-kHz voltage)."""
        rows = np.asarray(rows)
        return (
            (rows[:, None] * self.per_bin + np.arange(self.per_bin)).ravel()
            if self.per_bin > 1
            else rows
        )

    # 5.2 batches
    def _windows(self, X: torch.Tensor, rows) -> torch.Tensor:
        idx = torch.from_numpy(window_index(rows, self.cfg["window"], self.per_bin)).to(self.device)
        return X[idx]  # (len(rows), window · per_bin, D)

    def _forward_rows(self, X: torch.Tensor, rows, batch: int = 256) -> np.ndarray:
        out = []
        for i in range(0, len(rows), batch):
            out.append(self.model(self._windows(X, rows[i : i + batch])).float().cpu().numpy())
        return np.concatenate(out)

    def _forward_all(self, X: torch.Tensor) -> np.ndarray:
        """Offline mode: the whole recording in one pass, padded to a multiple of 32 bins."""
        T = X.shape[0]
        pad = (-T) % 32
        Xp = torch.cat([X, X[-1:].expand(pad, -1)]) if pad else X
        return self.model(Xp[None])[0, :T].float().cpu().numpy()

    # 5.3 training
    def fit(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        fit_rows,
        val_rows=None,
        epochs: int = 100,
        patience: int = 10,
        verbose: bool = False,
    ) -> "NetDecoder":
        """Train on fit_rows; if val_rows is given, stop early on validation r.

        1. Keep rows with a full window; fit the feature scaler (ev.TrainScaler, with its 10-SD outlier
           rule) and the target mean/SD on those rows only.
        2. Each epoch: shuffle the rows, AdamW steps on mse_corr_loss (FingerFlex's loss in offline mode),
           gradients clipped at 1 as in FingerFlex's recipe.
        3. With val_rows: predict them after every epoch, keep the weights with the best mean r over the
           scored fingers, and stop after `patience` epochs without improvement. Without val_rows: train
           exactly `epochs` epochs (the refit on all training rows).
        Sets self.history = {'loss', 'val_r'}, self.best_epoch, self.fit_s, self.n_params."""
        t0 = time.time()
        W, rng = self.cfg["window"], np.random.default_rng(self.seed)
        fit_rows = np.asarray(fit_rows)
        fit_rows = fit_rows[fit_rows >= W - 1]
        torch.manual_seed(self.seed)

        self.xs = ev.TrainScaler().fit(X.reshape(X.shape[0], -1), self._sample_rows(fit_rows))
        self.y_m, self.y_s = Y[fit_rows].mean(0), Y[fit_rows].std(0) + 1e-8
        Xt = self._scale(X)
        Yt = torch.from_numpy(((Y - self.y_m) / self.y_s).astype(np.float32)).to(self.device)

        D = Xt.shape[1]
        n_elec = X.shape[1] if self.per_bin > 1 else None
        self.model = build(self.arch, D, self.cfg, n_elec).to(self.device)
        self.n_params = sum(p.numel() for p in self.model.parameters())
        opt = torch.optim.AdamW(
            self.model.parameters(), lr=self.cfg["lr"], weight_decay=self.cfg["wd"]
        )
        B, lam = self.cfg.get("batch", 128), self.cfg.get("lam", 0.5)

        self.history, best, best_state, bad = {"loss": [], "val_r": []}, -np.inf, None, 0
        for ep in range(epochs):
            self.model.train()
            losses = []
            perm = fit_rows[rng.permutation(len(fit_rows))]
            for i in range(0, len(perm), B):
                rows = perm[i : i + B]
                xb = self._windows(Xt, rows)
                if self.offline:
                    idx = torch.from_numpy(window_index(rows, W)).to(self.device)
                    loss = mixed_mse_cosine_loss(
                        self.model(xb).transpose(1, 2), Yt[idx].transpose(1, 2)
                    )
                else:
                    loss = mse_corr_loss(
                        self.model(xb), Yt[torch.from_numpy(rows).to(self.device)], lam
                    )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                losses.append(loss.item())
            self.history["loss"].append(float(np.mean(losses)))

            if val_rows is None:
                continue
            r = ev.score(Y[val_rows], self._predict_t(Xt)[val_rows])["r"]
            self.history["val_r"].append(float(r))
            if verbose:
                print(f"  epoch {ep + 1}: loss {self.history['loss'][-1]:.4f}  val r {r:.3f}")
            if r > best + 1e-4:
                best, bad, self.best_epoch = r, 0, ep + 1
                best_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        else:
            self.best_epoch = epochs
        self.fit_s = time.time() - t0
        return self

    # 5.4 prediction
    @torch.no_grad()
    def _predict_t(self, Xt: torch.Tensor) -> np.ndarray:
        self.model.eval()
        T = Xt.shape[0] // self.per_bin
        P = np.full((T, 5), np.nan)
        if self.offline:
            P[:] = self._forward_all(Xt)
        else:
            rows = np.arange(self.cfg["window"] - 1, T)
            P[rows] = self._forward_rows(Xt, rows, 64 if self.per_bin > 1 else 256)
        return P * self.y_s + self.y_m

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predicted finger positions for a whole recording, shape (bins, 5), in glove units. In causal mode
        the first window − 1 bins (no full window) are NaN."""
        return self._predict_t(self._scale(X))

    # 5.5 saving
    def save(self, path) -> None:
        """Weights, scalers, config and training history in one file (outputs/models/ is git-ignored)."""
        n_elec = self.xs.m.shape[0] if self.per_bin > 1 else None
        torch.save(
            dict(
                arch=self.arch,
                input=self.input,
                cfg=self.cfg,
                seed=self.seed,
                xs_m=torch.as_tensor(self.xs.m),
                xs_s=torch.as_tensor(self.xs.s),
                y_m=torch.as_tensor(self.y_m),
                y_s=torch.as_tensor(self.y_s),
                D=int(self.xs.m.size),
                n_elec=n_elec,
                history=self.history,
                best_epoch=self.best_epoch,
                fit_s=self.fit_s,
                state={k: v.cpu() for k, v in self.model.state_dict().items()},
            ),
            path,
        )

    @classmethod
    def load(cls, path, device=DEVICE) -> "NetDecoder":
        d = torch.load(path, map_location="cpu", weights_only=True)
        dec = cls(d["arch"], d["input"], d["cfg"], d["seed"], device)
        dec.xs = ev.TrainScaler()
        dec.xs.m, dec.xs.s, dec.y_m, dec.y_s = (
            d[key].numpy() for key in ("xs_m", "xs_s", "y_m", "y_s")
        )
        dec.model = build(d["arch"], d["D"], d["cfg"], d["n_elec"]).to(device)
        dec.model.load_state_dict(d["state"])
        dec.n_params = sum(p.numel() for p in dec.model.parameters())
        dec.history, dec.best_epoch, dec.fit_s = d["history"], d["best_epoch"], d["fit_s"]
        return dec


# ── 6 · Hyper-parameter search space ──────────────────────────────────────────
SPACE = {
    "mlp": dict(window=[13, 25, 50], d=[16, 32, 64], hidden=[128, 256], p=[0.2, 0.3, 0.5]),
    "fingerflex": dict(
        window=[64, 128], d=[16, 32], p=[0.1, 0.2, 0.3]
    ),  # 32 crashes Apple's GPU driver (1-bin deepest layer)
    "gru": dict(
        window=[25, 50, 100], d=[32, 64], hidden=[64, 128], layers=[1, 2], p=[0.1, 0.2, 0.3]
    ),
    "cnn+transformer": dict(window=[25, 50, 100], d=[32, 64], layers=[1, 2], p=[0.1, 0.2, 0.3]),
}
# FingerFlex's reference training settings: 2.56-s window,
# learning rate 8.42e-5, weight decay 1e-6, batches of 128
FINGERFLEX_REFERENCE = dict(window=64, d=32, p=0.1, lr=8.42e-5, wd=1e-6, lam=0.5, batch=128)


def sample_configs(arch: str, n: int, seed: int = 0) -> list[dict]:
    """n random configs for one architecture: its own SPACE plus lr (1e-4 … 3e-3, log-uniform), weight
    decay (1e-5 … 1e-2, log-uniform) and λ ∈ {0, 0.25, 0.5, 1}. FingerFlex's first config is
    FINGERFLEX_REFERENCE, so its search starts from the reference settings."""
    rng = np.random.default_rng(seed)
    out = [dict(FINGERFLEX_REFERENCE)] if arch == "fingerflex" else []
    while len(out) < n:
        c = {k: v[rng.integers(len(v))] for k, v in SPACE[arch].items()}
        c.update(
            lr=float(10 ** rng.uniform(-4, np.log10(3e-3))),
            wd=float(10 ** rng.uniform(-5, -2)),
            lam=float([0, 0.25, 0.5, 1.0][rng.integers(4)]),
            batch=128,
        )
        out.append({k: (v.item() if hasattr(v, "item") else v) for k, v in c.items()})
    return out
