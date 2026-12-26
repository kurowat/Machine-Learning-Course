# datasets

This folder holds the raw dataset; it is not committed. See the root
[README](../README.md#how-to-setup-linux) for the download and setup steps.

## File expected here

- `emotions.csv` (49 MB) — from Kaggle:
  [EEG Brainwave Dataset: Feeling Emotions](https://www.kaggle.com/datasets/birdy654/eeg-brainwave-dataset-feeling-emotions)
  (Bird et al.). Muse-headband EEG from 2 subjects recorded while watching
  emotion-evoking film clips.

## Contents of `emotions.csv`

- 2,132 rows (EEG slices) × 2,549 columns
- 2,548 numeric features per slice: statistics of EEG channels `_a`/`_b`
  (mean, mean-derivative, min/max, stddev, quartiles, entropy,
  covariance/correlation/eigenvalues, moments) plus 1,500 FFT coefficients
- 1 `label` column with exact values: `NEGATIVE` (708), `NEUTRAL` (716),
  `POSITIVE` (708)
