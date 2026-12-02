# Table II · Test correlation by decoder and input

| Decoder | LMP | HG | LMP+HG | HG-causal | Wavelet | Raw (1 kHz) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Least squares | 0.255 | 0.423 | 0.433 | 0.406 | 0.310 | — |
| Kalman | 0.173 | 0.396 | 0.400 | 0.376 | 0.392 | — |
| Ridge | 0.261 | 0.433 | 0.442 | 0.417 | 0.426 | — |
| MLP | — | — | 0.529 | — | — | — |
| CNN+Transformer | — | — | 0.535 | — | — | — |
| FingerFlex | — | — | 0.555 | — | — | — |
| GRU | — | 0.523 | 0.596 | 0.480 | 0.406 | 0.372 |

Values are mean test Pearson *r* across three subjects. Network results average three seeds, except for the raw-voltage GRU (one seed). The wavelet input uses six bands for the linear models and 30 frequencies for the GRU. A dash marks an unevaluated combination.
