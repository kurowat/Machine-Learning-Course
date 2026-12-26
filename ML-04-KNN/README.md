# ML-04-KNN

k-Nearest Neighbors classification of emotion (positive / neutral /
negative) from EEG slices in the Kaggle
[EEG Brainwave Dataset: Feeling Emotions](https://www.kaggle.com/datasets/birdy654/eeg-brainwave-dataset-feeling-emotions).

## Dataset and Experiment Setup

| Setting | Value |
|---|---|
| Dataset | `emotions.csv` — Muse-headband EEG recorded during emotion-evoking film clips |
| Rows | 2,132 EEG slices; no missing values, exact duplicates, infinities, or constant features |
| **Target** | **`label`: `NEGATIVE` 708 (33.2%), `NEUTRAL` 716 (33.6%), `POSITIVE` 708 (33.2%)**, encoded 0/1/2 in that order |
| Features (2,548) | Per-slice statistics for EEG channels `_a`/`_b`: mean, mean-derivative, min/max, stddev, quartiles, entropy, covariance/correlation/eigenvalues, moments, and 1,500 FFT coefficients |
| Split | Stratified 80/20 (seed 42): 1,705 train / 427 test |
| Algorithm | `Pipeline(scaler → PCA → KNeighborsClassifier)`; scaler and PCA refit inside every CV fold |

## Results

Selected model: `StandardScaler + KNeighborsClassifier(k=1, weights="uniform", p=1)`,
no PCA (all 2,548 features), chosen by 5-fold CV on the training rows
(CV balanced accuracy 0.9641).

Test split (427 slices):

| Metric | Value |
|---|---|
| Accuracy | 0.9555 |
| Balanced accuracy | 0.9554 |

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| NEGATIVE | 0.9139 | 0.9718 | 0.9420 | 142 |
| NEUTRAL | 0.9862 | 1.0000 | 0.9931 | 143 |
| POSITIVE | 0.9695 | 0.8944 | 0.9304 | 142 |

![Confusion matrix](figures/04_confusion_matrix.png)

## Tuning

Grid: 2 scalers × 5 PCA settings (passthrough, 10, 30, 50, 100) × k ∈
{1, 3, 5, 7, 9, 11, 15} × {uniform, distance} weights × p ∈ {1, 2} = 280
configurations, scored by balanced accuracy.

- **Scaler mattered most**: `StandardScaler` (mean CV balanced accuracy
  0.943) over `RobustScaler` (0.806).
- **Distance**: Manhattan (`p=1`, best 0.9641) over Euclidean (`p=2`, best 0.9541).
- **PCA was not needed**: passthrough (best 0.9641) edged out the best PCA
  setting (10 components, 0.9565); smaller k was better throughout
  (best-per-k 0.964 at k=1 down to 0.937 at k=15), and `weights` made no
  difference at k=1.

![Tuning: score vs k](figures/03_tuning_vs_k.png)

## Limitations

- The recordings come from only two people, and the file has no
  subject/session column, so performance on a new person cannot be assessed here.
- Slices from the same recording session can appear in both train and test,
  which likely inflates the test score.
- Labels are assigned by the film clip shown, not by verified felt emotion.

## How to Setup (Linux)

Requirements: Python 3.10+. Place `emotions.csv` (downloaded from the
Kaggle dataset above) in `datasets/`, then:

```bash
cd ML-04-KNN
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_all.py
```

## References

- Bird, J. J., et al. *EEG Brainwave Dataset: Feeling Emotions*. Kaggle.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python.
  *JMLR* 12, 2825–2830.
