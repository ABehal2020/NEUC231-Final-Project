# Table III · Two causal decoders as systems

| Measure | Ridge (causal HG) | GRU (causal HG, 4 s) |
| --- | :---: | :---: |
| Test r (seed 0) | 0.417 | 0.468 |
| Test R² (seed 0) | 0.039 | -0.021 |
| Task success (%) | 85 | 70 |
| Time to target (s) | 0.52 | 0.73 |
| Filter delay, 8 bands (ms) | 108 | 108 |
| Filter delay, 2 bands (ms) | 29 | — |
| Median streaming step (ms) | 0.33 | 1.3 |
| Weights (KiB) | 14.5 | 309 |
| Test r, 20 electrodes lost | 0.31 | 0.32 |
| Test r, 20 dB SNR | 0.38 | 0.29 |

Task outcomes use zero added latency and give each subject equal weight. The measured hand reached the target in 0.44 s. Streaming times are CPU measurements from the original experiment. The two-band filter was evaluated with ridge only.
