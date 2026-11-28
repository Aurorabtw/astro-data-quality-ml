# Astronomy data-quality ML: per-fault detection vs. false alarms

A small, runnable demo of the idea behind our paper:

> **Tasneem Rahman, Md Abu Rayhan, Md Sazzad Anam Samin, Nusrat Kaniz Khan.**
> *Exploring SVM and CNN Behavior Across Kepler Optical Light Curves and TART Radio Visibilities.*
> Accepted at the 12th IEEE International Conference on Sustainable Technologies and Engineering
> (**IEEE iCOSTE 2026**), Cox's Bazar, Bangladesh.

Automated quality control of astronomical data is often summarized by one aggregate score.
That score can hide **which faults** a model actually catches and **how often it wrongly
flags a clean (original) observation**. This repository reproduces the protocol in miniature
on public Kepler light curves, so you can see the effect in under a minute on a laptop CPU.

![Detection per fault condition and false alarms on original data](results/detection_vs_false_alarms.png)

## What the paper found

Taken from the paper's abstract:

- Models were evaluated under a **controlled-corruption protocol** on two data types:
  **230 Kepler light curves** and **793 TART (Transient Array Radio Telescope) visibility
  sessions from 13 sites in 10 countries**. Each source keeps its original observation and gets
  deterministically corrupted copies for **random data loss, structured coverage loss,
  calibration error, or contamination at three severity levels**.
- Data were split by source, and TART was split **by country**, so test sites were unseen in
  training. An SVM on engineered features and a CNN on structured input were compared with
  logistic regression, random forest and Isolation Forest baselines, over five model seeds,
  with thresholds fixed before testing.
- **On TART, the CNN detected more corruptions than the SVM (0.91 vs. 0.79), but it also flagged
  49% of original sessions, compared with 2.5% for the SVM.** These false alarms and most of the
  CNN's extra detection came from one held-out site, where ranking remained good.
- **On Kepler, the random forest had the highest balanced accuracy (0.943) and fewer false alarms
  than the SVM (FPR 0.057 vs. 0.100).**
- Radio calibration error was the hardest category for all models, and no model was best for
  every category. The paper recommends **reporting fault-specific detection together with false
  alarms on original data**.

## What this demo shows

The demo runs the same kind of experiment on **25 public Kepler stars** (Kepler Q1, long cadence).
Run with the defaults, it gives these numbers (from [`results/results.md`](results/results.md)):

| Model | Balanced accuracy | ROC AUC | Detection (all 12 conditions) | **False alarms on originals** |
|---|---|---|---|---|
| SVM (engineered features) | 0.870 | 0.948 | 0.808 | **0.094** |
| 1D CNN (time view) | 0.911 | 0.980 | 0.920 | **0.123** |
| Random forest (same features as SVM) | 0.886 | 0.974 | 0.785 | **0.013** |

Mean over 5 model seeds. The SVM is deterministic, so its spread is zero.

How to read it:

- All three models have ROC AUC ≥ 0.948 and balanced accuracy between 0.87 and 0.91. From those
  numbers alone they look about the same.
- They behave differently. The CNN catches the most corruptions, but it flags 12% of clean
  windows. The random forest flags about 1% of clean windows, but it misses more faults.
- Per-fault detection shows where they differ. Gaps in coverage (random and structured data
  loss) are easy for every model. **Calibration error (slow drift) is the hardest category for
  all three** (detection 0.43 to 0.76). Weak contamination at s = 0.1 is also hard for the
  feature-based models.

These numbers come from a deliberately small setup. **Do not compare them with the paper's
numbers.**

## Quickstart

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python run_demo.py            # 5 model seeds; ~15 s on a laptop CPU
python run_demo.py --seeds 1  # faster smoke test
```

Tested with Python 3.14 on Windows (numpy 2.5, pandas 3.1, scikit-learn 1.9, matplotlib 3.11,
torch 2.15 CPU). Fixed seeds make the outputs deterministic: two runs on the same machine
gave identical result files.

Outputs (written to `results/`):

| File | Contents |
|---|---|
| `results.md` | Summary table, detection by fault family, detection by condition |
| `detection_vs_false_alarms.png` | The figure above |
| `summary_per_seed.csv` | Balanced accuracy, ROC AUC, grid detection and false-alarm rate per model and seed |
| `per_condition_per_seed.csv` | Detection rate per model, seed, fault and severity |

## How the demo works

1. **Data.** `data/kepler_q1/` holds 25 Kepler Q1 long-cadence light curves (about 1,624 cadences
   and 33.5 days each). They were downloaded from MAST with `lightkurve` (Kepler pipeline, NaNs
   removed, normalized, flattened with a 401-cadence window). The stars are well-known
   planet hosts. Planets are not part of this task; the stars only provide realistic
   photometry. `scripts/download_kepler.py` rebuilds the files.
2. **Split by star.** 15 train, 4 validation and 6 test stars (data seed 42). No star appears
   in two splits.
3. **Windows.** Each star is cut into 16 windows of random length (10 to 22 days). Each window
   gives one **original** sample and one **corrupted copy** with an assigned fault condition
   (assigned round-robin over the 12 conditions).
4. **Controlled corruptions** (`src/corruptions.py`), each at severity s ∈ {0.1, 0.2, 0.3}.
   σ is the robust flux scale (1.4826 × MAD):
   - *random data loss*: remove round(s·N) random cadences
   - *structured coverage loss*: remove one contiguous block covering a fraction s of the time span
   - *calibration error*: add a drift 10sσ·[0.6t + 0.4 sin(πkt + φ)], with t ∈ [-1, 1]
   - *contamination*: add Gaussian offsets with std (3 + 20s)σ to round(s·N) random cadences
5. **Stress grid.** Every test window also gets all 12 conditions. Every condition is
   therefore measured on the same windows.
6. **Models** (`src/models.py`):
   - SVM (RBF) and random forest on 17 engineered features (`src/features.py`) that describe
     cadence, coverage, scatter, outliers, trend and autocorrelation.
   - A small 1D CNN (3 conv blocks, global average pooling) on a 2-channel, 256-bin time view:
     binned robust flux residual plus per-bin cadence occupancy.
7. **Thresholds** are chosen on the validation stars to maximize balanced accuracy. They are
   frozen before the test stars are scored.
8. **Metrics:** balanced accuracy and ROC AUC on the balanced test set, **false-alarm rate on
   original test windows**, and **detection rate per fault condition** on the stress grid.

## How this differs from the paper

This is a **simplified demo, not the paper's pipeline**:

| | Paper | This demo |
|---|---|---|
| Kepler data | 230 DR25 light curves, all quarters | 25 stars, Quarter 1 only, 16 windows per star |
| Radio data | 793 TART sessions, 13 sites, held-out countries | Not included (see below) |
| Models | SVM, CNN, logistic regression, random forest, Isolation Forest | SVM, 1D CNN, random forest (fixed hyperparameters) |

**TART radio visibilities.** The paper's second data type is complex visibilities from
[TART](https://tart.elec.ac.nz/) radio telescopes. It uses the same four fault families,
adapted to interferometry: zeroed baselines, dropped antennas, per-antenna gain and phase
errors, and correlated bursts. Leave-country-out evaluation on TART is where the CNN's false
alarms reached 49%. Reproducing that part needs hundreds of multi-site sessions, so this demo
is Kepler-only.

## Folder map

```
astro-data-quality-ml/
├── run_demo.py               # one command: data -> corruptions -> models -> results/
├── src/
│   ├── corruptions.py        # 4 fault families x 3 severities, deterministic seeds
│   ├── features.py           # engineered features (SVM/RF) and 2-channel time view (CNN)
│   ├── models.py             # SVM, random forest, 1D CNN (PyTorch)
│   └── plotting.py           # detection-vs-false-alarm figure
├── scripts/
│   └── download_kepler.py    # optional: rebuild data/kepler_q1 from MAST with lightkurve
├── data/kepler_q1/           # 25 Kepler Q1 long-cadence light curves (CSV, public NASA data)
├── results/                  # generated tables and figure (committed for reference)
├── requirements.txt
└── LICENSE
```

## Data credit

This demo uses data collected by the Kepler mission and obtained from the Mikulski Archive for
Space Telescopes (MAST). Funding for the Kepler mission is provided by the NASA Science Mission
Directorate. Light curves were retrieved with
[Lightkurve](https://docs.lightkurve.org/).

## License

Code is released under the MIT License (see `LICENSE`). Kepler data are public NASA data.
