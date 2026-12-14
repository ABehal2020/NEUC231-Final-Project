# Data: BCI Competition IV, Dataset 4 (finger flexion from ECoG)

Raw files in `raw/` are MATLAB v5 `.mat` files (load with `scipy.io.loadmat`). Raw data (`subN_comp.mat`) are > 100 MB, so it is recommended to be downloaded directly from the original [project website](https://www.bbci.de/competition/iv/). We made `subN_testlabels.mat` files directly downloadable from this repository.

The dataset has 3 subjects, and each subject has two files:

| File | Variables | Contents |
|---|---|---|
| `subN_comp.mat` | `train_data`, `train_dg`, `test_data` | Competition file: training ECoG + finger labels, and test ECoG with no labels |
| `subN_testlabels.mat` | `test_dg` | True finger flexion for the test set (released after the competition) |

## Arrays

All arrays are **time × channel** (rows are samples, columns are channels or fingers). Everything is sampled at **1000 Hz**.

| Variable | Shape | Meaning |
|---|---|---|
| `train_data` | (400000, C) | ECoG voltage, 400 s of training data, C electrodes |
| `train_dg` | (400000, 5) | Finger flexion from the data glove, training period |
| `test_data` | (200000, C) | ECoG voltage, 200 s of test data |
| `test_dg` | (200000, 5) | Finger flexion from the data glove, test period |

Row `t` of `*_data` lines up in time with row `t` of the matching `*_dg`.

**Finger columns (`*_dg`):** 0 = thumb, 1 = index, 2 = middle, 3 = ring, 4 = little. Values are float64 glove readings in arbitrary units (higher = more flexed). The glove was recorded at 25 Hz and upsampled to 1 kHz, so the trace is piecewise constant and changes only about every 40 samples.

## Per-subject details

| Subject | ECoG channels (C) | `train_data` dtype | `test_data` dtype |
|---|---|---|---|
| sub1 | 62 | int32 | int16 |
| sub2 | 48 | int32 | int32 |
| sub3 | 64 | int16 | int32 |

The channel count differs because each patient had a different electrode grid. ECoG values are stored as integers, and the dtype is not consistent even within a subject, so **cast to float (e.g. `.astype(np.float64)`) before filtering or doing any arithmetic**. None of the arrays contain NaNs.

## Loading example

```python
import scipy.io as sio
import numpy as np

comp = sio.loadmat("raw/sub1_comp.mat")
lab  = sio.loadmat("raw/sub1_testlabels.mat")

X_train = comp["train_data"].astype(np.float64)  # (400000, 62) ECoG
y_train = comp["train_dg"]                       # (400000, 5) finger flexion
X_test  = comp["test_data"].astype(np.float64)   # (200000, 62) ECoG
y_test  = lab["test_dg"]                         # (200000, 5) finger flexion
```
