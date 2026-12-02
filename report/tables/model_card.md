# Table IV · Model card

| Measure | Ridge | GRU |
| --- | --- | --- |
| Inputs | LMP and 70–150 Hz high gamma, every 40 ms | LMP and 70–150 Hz high gamma, every 40 ms |
| Outputs | Five finger positions; four scored | Five finger positions; four scored |
| Mapping | Linear readout of 13 bins (520 ms) | 64-unit projection, 128-unit GRU, last readout of 100 bins (4 s) |
| Training | Validation-selected penalties (S1/S2/S3): 10⁴/10⁵/10⁴; refit on the training recording | AdamW, MSE on standardized targets; batch 128, stop on validation r (patience 10; up to 100 epochs) |
| Held-out r | 0.442 | 0.586 |
| Held-out R² | 0.070 | 0.054 |
| Held-out MSE | 0.765 | 0.752 |
| Chance r (95th percentile) | 0.089 | 0.078 |
| Three-seed test r | — | 0.596 |
| Parameters across subjects | 5,985–8,325 | 81,221–83,525 |
| Weights (KiB) | 23.4–32.5 | 317.3–326.3 |
| Median CPU step range (ms) | 0.007–0.010 | 0.959–1.019 |
| Intended use | Offline, within-subject decoding of cued movements | Offline, within-subject decoding of cued movements |
| Limitations | Three subjects; zero-phase filters use future samples; clinical use untested | Three subjects; zero-phase filters use future samples; clinical use untested |
