# Decoding individual finger flexion from ECoG

**Aditya Behal, Vi Ha Nguyen, Jun Xun Ong and Wooseok Jung** · NEUC231 final project

A gated recurrent unit (GRU) predicted held-out finger movements with a mean correlation of 0.596, compared with 0.555 for FingerFlex and 0.442 for ridge regression. Good predictions tracked individual finger movements. Some poor GRU predictions produced a full-sized movement on the wrong finger. We examine those examples, the frequencies and time lags used by the network, and the representation of individual fingers in its hidden state.

![VirtualHand](report/figures/07_virtual_hand.gif)
## Run the report

Install [Git LFS](https://git-lfs.com/) and [uv](https://docs.astral.sh/uv/), then run:

~~~sh
git lfs install
git clone https://github.com/ABehal2020/NEUC231-Final-Project.git
cd NEUC231-Final-Project
uv sync --locked
uv run --locked python reproduce.py
~~~

This replays the offline FingerFlex and GRU checkpoints, the causal GRU and both sets of ridge predictions against the held-out glove recordings. It checks 27 subject-level results, ranks the GRU examples, and writes ten figure sources and five tables to `outputs/report/`. CPU is the default. Use `--device mps` or `--device cuda` for checkpoint scoring on a supported accelerator. The example-window analysis uses the original CPU inference path.

### Executed notebooks

Open the notebooks on GitHub to see their outputs, or run `uv run --locked jupyter lab notebooks` to rerun them locally.

| Notebook | What it shows |
|---|---|
| [1 · Checkpoint replay](notebooks/01_checkpoint_replay.ipynb) | Subject and seed scores for FingerFlex, GRU and ridge. |
| [2 · Report figures and tables](notebooks/02_report_figures_and_tables.ipynb) | All ten figures and five tables in the NEUC231 edition, including both appendix cards. |
| [3 · Decoding examples](notebooks/03_decoding_examples.ipynb) | Selection of the two highest- and two lowest-scoring non-overlapping windows for each decoder, with the glove, both predictions and high gamma on the same time axis. |

### Figures

Numbers follow the NEUC231 manuscript. The links open the full source panels. The manuscript crops the gain/offset and finger-selection figures.

| Source figure | Analysis | Underlying measurements |
|---|---|---|
| [1 · Streaming system](report/figures/07_system.png) | [Streaming and actuation](scripts/07_closed_loop.py) | [CPU timing](report/data/timing.csv), [task outcomes](report/data/task.csv) |
| [2 · Held-out performance](report/figures/04_comparison.png) | [Ridge and GRU comparison](scripts/04_comparison.py) | [Subject and seed scores](report/data/accuracy.csv) |
| [3 · Gain and offset](report/figures/04_gain_offset.png) | [Decomposition of R²](scripts/04_comparison.py) | [Per-finger values](report/data/gain_offset.csv) |
| [4 · Strong and weak GRU examples](report/figures/examples.png) | [Window selection and plotting](src/finger_flexion/examples.py) | [Selected windows](report/data/example_windows.csv), [electrodes used in the traces](report/data/example_electrodes.csv) |
| [5 · New-subject calibration](report/figures/05_transfer.png) | [Cross-subject transfer](scripts/05_cross_subject.py) | [Calibration length, subject and seed](report/data/transfer.csv) |
| [6 · Frequency and lag attribution](report/figures/06_saliency_profiles.png) | [Integrated gradients on the wavelet GRU](scripts/06_interpretability.py) | [Attribution profiles](report/data/saliency_profiles.csv), [electrode overlap](report/data/electrode_overlap.csv), [electrode agreement](report/data/electrode_agreement.csv) |
| [7 · Finger-class separation](report/figures/06_wasserstein.png) | [Sliced Wasserstein distance against time-shifted labels](scripts/06_interpretability.py) | [Class-pair distances relative to chance](report/data/separation.csv) |
| [8 · Virtual hand](report/figures/07_closed_loop.png) | [Actuation and window selection](scripts/07_closed_loop.py) | [Measured and decoded positions](report/data/hand_window.csv) |
| [9 · Finger-selection task](report/figures/07_task.png) | [Target, dwell and success rules](scripts/07_closed_loop.py) | [Trial outcomes and added latency](report/data/task.csv) |
| [10 · Delay and accuracy](report/figures/08_latency.png) | [Filter banks and output lag](scripts/08_tradeoffs.py) | [Filter banks](report/data/filter_banks.csv), [decoder lags](report/data/lag.csv) |

### Tables and cards

| Report table | Source |
|---|---|
| [I · Chosen network configurations](report/tables/network_configurations.md) | [Validation search](report/data/network_search.csv), [architecture definitions](src/finger_flexion/networks.py) |
| [II · Test correlation by decoder and input](report/tables/decoder_accuracy.md) | [Held-out scores](report/data/accuracy.csv), [linear](scripts/02_linear_decoders.py) and [neural](scripts/03_neural_decoders.py) analyses |
| [III · Two causal decoders as systems](report/tables/causal_systems.md) | [Timing](report/data/timing.csv), [compute](report/data/compute.csv), [robustness](report/data/robustness.csv), [task outcomes](report/data/task.csv) |
| [IV · Model card](report/tables/model_card.md) | [Offline ridge and GRU performance and resource use](src/finger_flexion/cards.py) |
| [V · Dataset card](report/tables/dataset_card.md) | [Competition MATLAB files](data/raw/), [recording dimensions and protocol](src/finger_flexion/cards.py) |

The thumb, index, middle and little finger contribute equally to each subject’s score. Figure 2 shows the logged seed-0 GRU (*r* = 0.586) and the range of the three seeds. Table II averages the three seeds (*r* = 0.596). Figure 6 uses a separate GRU trained on 30 wavelet frequencies. Figures 4 and 7 use the main LMP+HG GRU. Finger-class separation and integrated gradients use validation data. The example windows come from test data after model selection.

## Data and checkpoints

The [recordings](data/raw/) contain all three original training/test ECoG files and all three test glove files. Git LFS stores the three large MATLAB recordings. Each subject contributed 400 s of training data and 200 s of test data. [Replay inputs](report/inputs/) contain precomputed test features and ridge predictions. The [24 saved networks](checkpoints/) include three seeds each of FingerFlex and the offline LMP+HG GRU per subject, plus the logged causal and wavelet GRUs. The original ridge runs saved predictions. Stage 02 rebuilds their coefficients.

Dataset providers: Kai J. Miller (University of Washington) and Gerwin Schalk (Wadsworth Center). [Task description](https://www.bbci.de/competition/iv/desc_4.pdf) · [Recordings](https://www.bbci.de/competition/iv/#dataset4) · [Test labels](https://www.bbci.de/competition/iv/results/) · [FingerFlex method](https://arxiv.org/abs/2211.01960).

## Rebuild from raw recordings

To recompute the validation attributions, electrode rankings and class distances using the released weights:

~~~sh
uv run --locked python rebuild.py 01_preprocessing_features
uv run --locked python scripts/06_interpretability.py
~~~

For a full rebuild, `uv run --locked python rebuild.py all --device auto` runs preprocessing, model selection, training, cross-subject transfer, interpretation, the simulated hand, engineering experiments, and window ranking. Results from new fits go to `outputs/`. Training and the wavelet features can take hours. Use `python rebuild.py --help` for the stage names. To exercise the training path briefly, `uv run --locked python scripts/smoke_training.py --device cpu` fits miniature models for two epochs, then checks checkpoint save and load.
