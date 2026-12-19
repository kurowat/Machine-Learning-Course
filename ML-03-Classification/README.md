# ML-03-Classification

Decision Tree classification of one household's daily electricity use.
Using the same dataset and the same daily features as ML-02-Clustering,
the task is to predict whether a day is a **weekend** or a **weekday**
from that day's consumption alone. The label comes from the calendar
(`Date`); the calendar itself is never used as a feature, so there is
no leakage — the tree must infer day type from behaviour.

## Dataset and Experiment Setup

| Setting | Value |
|---|---|
| Dataset | [Household Electric Power Consumption](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set) (same file as ML-02) |
| Households | 1 |
| Period | 2006-12-17 – 2010-11-25 (after cleaning) |
| Raw rows | 2,075,259 minute records |
| Cleaning | Identical to ML-02: drop days with ≥ 10 missing sub-metering minutes (31 days), forward-fill remaining gaps, keep only complete 1,440-minute days |
| Final samples | **1,411 complete days** — `results/daily_features.csv` is byte-identical to ML-02's |
| Base features | 12 daily features (3 meters × 4 periods, Wh: Kitchen, Laundry_Room, HVAC_WaterHeater × Night/Morning/Afternoon/Evening) |
| Engineered features | `total_Wh` (sum of the 12), 3 meter shares of total, 4 period shares of total → **20 features**. A tree cannot add or divide features itself, so these give it sum/ratio splits for free |
| **Label** | **`is_weekend`: 1 if Saturday/Sunday, else 0** — Weekday 1,014 days (71.9%), Weekend 397 days (28.1%) |
| Algorithm | Decision Tree (`DecisionTreeClassifier`) |
| Scaler | **None** — tree splits are order-based, so monotonic rescaling (Standard/MinMax/Robust) cannot change them. A deliberate contrast with ML-02's scaler tuning |
| Split | Stratified 80/20 (seed 42): 1,128 train / 283 test days |
| Tuning | 5-fold stratified CV on the train split, scored by **balanced accuracy** |
| Metrics | Accuracy, balanced accuracy, per-class precision/recall/F1, confusion matrix |

Unused raw signals (as in ML-02): `Global_active_power`, `Global_reactive_power`,
`Voltage`, `Global_intensity`.

## Project Structure

```
ML-03-Classification/
├── datasets/
│   └── household_power_consumption.txt   raw UCI minute data (not committed)
├── load_data.py            # step 1: raw file → results/raw.csv
├── preprocess.py           # step 2: daily cleaning → results/daily_features.csv (same as ML-02)
├── build_features.py       # step 3: + total/shares, is_weekend label → results/features.csv
├── tune_decision_tree.py   # step 4: 336-config grid, 5-fold CV → results/best_params.csv
├── train_decision_tree.py  # step 5: tuned (+ default baseline) fit → model .pkl + test predictions
├── evaluation.py           # step 6: metrics vs baselines, confusion matrix, report
├── plot_result.py          # step 7: results/*.csv → figures/01..08
├── run_all.py              # runs steps 1–7 in order
├── requirements.txt        # scikit-learn, matplotlib, numpy, pandas
├── results/                # generated CSV tables + model pickles
└── figures/                # generated PNG plots (01_daily_features … 08_baseline_vs_tuned)
```

## Classification Performance (held-out test split, 283 days)

Accuracy alone is misleading here (the majority-class row below scores
0.72), so balanced accuracy and weekend recall are the headline numbers.

| Model | Accuracy ↑ | Balanced acc. ↑ | Weekend precision | Weekend recall | Weekend F1 |
|---|---|---|---|---|---|
| **Tuned tree** | **0.7809** | **0.7943** | 0.58 | **0.825** | **0.680** |
| Default tree (all defaults) | 0.7703 | 0.7339 | — | 0.650 | 0.615 |
| Majority class (always weekday) | 0.7173 | 0.5000 | 0.00 | 0.000 | 0.000 |

Confusion matrix (tuned): of 203 true weekdays, 155 correct / 48 called
weekend; of 80 true weekends, 66 caught / 14 missed. Tuning's main gain
over the default tree is weekend recall (0.65 → 0.83) at a small
weekday-recall cost (0.89 → 0.76) — exactly what `class_weight="balanced"`
is for. The test balanced accuracy (0.794) is above the CV estimate
(0.736); with only 283 test days (80 weekends) that gap is within
split-to-split noise, so the CV number is the conservative claim.

![Baseline vs tuned scores, overall and per class](figures/08_baseline_vs_tuned.png)

![Tuning: top configurations and best score per depth](figures/03_tuning_results.png)

## Fine-Tuning the Decision Tree

The grid is **3 criteria × 7 depths × 4 leaf sizes × 2 class weights ×
2 pruning values = 336 configurations**.

| Parameter | Values tested | Effect on result |
|---|---|---|
| **class_weight** | `None`, `balanced` | Dominant factor: every top-15 configuration uses `balanced` — it trades weekday recall for weekend recall, which balanced accuracy rewards |
| **max_depth** | 3, 4, 5, 6, 8, 10, `None` | Best-CV plateau from depth 4 upward (0.735–0.736); depth 3 slightly worse (0.725). Deeper does not overfit much once `min_samples_leaf` is large |
| **min_samples_leaf** | 1, 5, 10, 20 | 20 appears in the tied-best configs; large leaves act as pruning |
| **criterion** | `gini`, `entropy`, `log_loss` | Negligible differences (top configs tie at 0.7364) |
| **ccp_alpha** | 0.0, 0.001 | Negligible at these values; appears/disappears across tied configs |

**Selected model:** `criterion=gini, max_depth=8, min_samples_leaf=20,
class_weight=balanced, ccp_alpha=0.0` (CV balanced accuracy 0.7364,
36 leaves). Several configurations tie at that score — the plateau
itself is the finding: beyond balanced class weights and depth ≥ 4,
the remaining knobs barely move this dataset.

![Feature importances of the tuned tree](figures/05_feature_importance.png)

Top features: `Morning_share` (0.386) splits the root — how much of the
day's energy falls in the morning separates typical weekend mornings
from weekday mornings — followed by `HVAC_WaterHeater_Morning` (0.184)
and `Kitchen_Afternoon` (0.180).

## How to Setup (Linux)

Requirements: Python 3.10+ and `unzip` (only if you download the archive).

```bash
# 1. Go to the project
cd ML-03-Classification

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Provide the dataset in datasets/household_power_consumption.txt
#    Download from Kaggle:
#    https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set
#    Put archive.zip in datasets/, then:
unzip datasets/archive.zip -d datasets/
#    (the file may also already be present locally)

# 5. Run the full pipeline
python run_all.py
```

## Summary

A Decision Tree predicts weekend vs weekday from consumption alone,
improving weekend recall from 0.65 (default tree) to 0.83 after tuning
— a supervised confirmation of the weekend-linked behaviour ML-02
found unsupervised. The tuning plateau shows that balanced class
weighting, not depth or criterion, is what matters here.

## References

- Hebrail, G., & Berard, A. (2012). *Individual Household Electric Power
  Consumption Data Set*. UCI Machine Learning Repository.
  <https://archive.ics.uci.edu/ml/datasets/individual+household+electric+power+consumption>
- *Household Electric Power Consumption*. Kaggle.
  <https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set>
- Breiman, L., Friedman, J., Olshen, R., & Stone, C. (1984).
  *Classification and Regression Trees*. Wadsworth.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in
  Python. *Journal of Machine Learning Research*, 12, 2825–2830.
