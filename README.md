# Bayesian Marathon Time Prediction

A lightweight Bayesian model for predicting marathon finishing times from an individual athlete's training data. The model requires minimal input — just a log of training runs (pace, distance, heart rate, date) and a small set of readily available, athlete-specific assumptions:

- **Max heart rate**: derived from age-based formulas or individual data
- **Marathon target HR**: ~85% of max HR
- **Pace-to-HR ratio**: from standard training pace charts (e.g., BAA)
- **Goal pace**: the athlete's goal marathon pace, i.e. our prior

With these inputs, the model produces a full posterior distribution over marathon finishing times — not just a point estimate — using only the athlete's own data.

## Methods

The project iteratively builds a posterior distribution over marathon pace through four modeling attempts:

1. **Bayesian Inference with Race-Pace Runs** (`simple_bayes.py`) — Uses only "marathon-pace" training runs as noisy measurements of true fitness.
2. **Heart Rate Normalization** (`heartrate_norm.py`) — Adjusts all training runs to marathon effort using a linear pace-to-HR conversion, enabling use of the full training dataset.
3. **Distance-Dependent Variance** (`distance_var.py`) — Scales observation variance inversely with run distance, weighting longer runs as more informative.
4. **Temporal Weighting** (`recency_weight.py`) — Adds week-based exponential weighting to emphasize recent fitness.

An additional script (`perrun_update.py`) compares batch vs. sequential Bayesian updating.

Shared utilities for data loading, pace conversion, and plotting live in `utils.py`.

## Data

CSV files contain training run data (distance, pace, heart rate, date) for three athletes across the Amsterdam and Boston Marathon training cycles.

## Usage

```bash
pip install -r requirements.txt
python simple_bayes.py       # Attempt 1
python heartrate_norm.py     # Attempt 2
python distance_var.py       # Attempt 3
python recency_weight.py     # Attempt 4
python perrun_update.py      # Batch vs. sequential comparison (equivalent output distributions, to illustrate viability of per-run prediction updates)
```

Plots require a LaTeX installation for rendered axis labels (`text.usetex = True` in matplotlib).
