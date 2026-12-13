# ML-02-Clustering

K-Means clustering of one household's daily electricity use. The pipeline turns
minute-level sub-metering data into 12 daily features (3 meters × 4 time
periods), evaluates baseline clusterings with k = 2 and k = 3, then tunes the
scaler / k / seed grid and selects the final model only from valid candidates.

## Dataset and Experiment Setup

| Setting | Value |
|---|---|
| Dataset | [Household Electric Power Consumption](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set) |
| Households | 1 |
| Period | 2006-12-17 – 2010-11-25 |
| Raw rows | 2,075,259 minute records |
| Raw dates | 1,442 |
| Signals kept | `Sub_metering_1` (kitchen), `Sub_metering_2` (laundry room), `Sub_metering_3` (water heater / air conditioner) |
| Missing-day rule | discard a day with **≥ 10** missing sub-metering minutes |
| Missing minutes | forward-fill remaining gaps on kept days |
| Day completeness | keep only days with exactly 1,440 minutes |
| Days discarded | 31 |
| Final samples | **1,411 complete days** |
| Features | 12 (3 meters × 4 periods, Wh) |
| Algorithm | K-Means |
| Scaler | StandardScaler |
| init | k-means++ |
| n_init | 10 |
| max_iter | 300 |
| tol | 1e-4 |
| algorithm | lloyd |
| random_state | 42 |
| k | **2 and 3** |
| Visualization | PCA 2D (seed 42) |
| Metrics | Silhouette, Davies–Bouldin, Calinski–Harabasz |

Unused raw signals: `Global_active_power`, `Global_reactive_power`, `Voltage`,
`Global_intensity` — they describe the whole house, not the individual
appliances we want to compare.

| Period | Hours | Features |
|---|---|---|
| Night | 00:00 – 05:59 | `Kitchen_Night`, `Laundry_Room_Night`, `HVAC_WaterHeater_Night` |
| Morning | 06:00 – 11:59 | `Kitchen_Morning`, `Laundry_Room_Morning`, `HVAC_WaterHeater_Morning` |
| Afternoon | 12:00 – 17:59 | `Kitchen_Afternoon`, `Laundry_Room_Afternoon`, `HVAC_WaterHeater_Afternoon` |
| Evening | 18:00 – 23:59 | `Kitchen_Evening`, `Laundry_Room_Evening`, `HVAC_WaterHeater_Evening` |

## Project Structure

```
ML-02-Clustering/
├── datasets/
│   └── household_power_consumption.txt   raw UCI minute data
├── load_data.py        # step 1: raw file → results/raw.csv
├── preprocess.py       # step 2: daily cleaning → results/daily_features.csv
├── k_mean.py           # step 3: elbow + k=2/k=3 labels + PCA
├── evaluation.py       # step 4: metrics, centroids, calendar crosstabs
├── tune_k_mean.py      # step 5: scaler × k × seed grid, validity flags, tuned model
├── plot_result.py      # step 6: results/*.csv → figures/01..14
├── run_all.py          # runs steps 1–6 in order
├── requirements.txt    # scikit-learn, matplotlib, numpy, pandas
├── results/            # generated CSV tables
└── figures/            # generated PNG plots (01_raw … 14_crosstab_tuned)
```

Pipeline flow:

```mermaid
flowchart TD
    A[Raw UCI dataset<br/>2,075,259 minute rows] --> B[load_data.py<br/>keep Date, Time, Sub_metering_1–3]
    B --> C[preprocess.py<br/>drop days with ≥10 missing minutes<br/>forward-fill remaining gaps<br/>keep complete 1,440-minute days]
    C --> D[12 daily features<br/>3 meters × 4 periods]
    D --> E[k_mean.py<br/>StandardScaler<br/>elbow k = 2–10<br/>K-Means k = 2, k = 3<br/>PCA 2D]
    E --> F[evaluation.py<br/>Silhouette · Davies–Bouldin · Calinski–Harabasz<br/>centroids + calendar crosstabs]
    D --> G[tune_k_mean.py<br/>3 scalers × k = 2–10 × 10 seeds<br/>stability ARI + validity flags]
    G --> H[valid-only selection<br/>standard scaler, k = 3, seed 3]
    H --> I[plot_result.py<br/>figures 01–14]
    F --> I
    I --> J[Report<br/>behavior analysis + expected outcomes]
```

## Clustering Performance

Each model is trained on the 1,411 × 12 standardized feature matrix. K-Means
assigns each day to one of k clusters by minimizing within-cluster inertia,
using k-means++ initialization with 10 restarts. PCA is applied afterwards only
to display the clusters in 2D.

| Model | Silhouette ↑ | Davies–Bouldin ↓ | Calinski–Harabasz ↑ | Cluster sizes (days) | Smallest cluster |
|---|---|---|---|---|---|
| k = 2 | **0.2147** | 2.4386 | **195.75** | 928 / 483 | **34.2%** |
| k = 3 | 0.2117 | **2.1621** | 169.68 | 83 / 445 / 883 | 5.9% |

More importantly, k = 2 only separates quiet days from busy days, while k = 3
isolates a third, distinct behavior.

The three behaviors found with k = 3:

| Cluster | Days | Weekday share | Mean total (Wh/day) | Profile |
|---|---|---|---|---|
| 0 | 83 | 36% | ~15,024 | **Night-active / hot-water-heavy**: `Kitchen_Night` ≈ 743 Wh (vs ≈ 9–17 in the other clusters), `HVAC_WaterHeater_Night` ≈ 2,241 Wh; weekend- and winter/summer-leaning |
| 1 | 445 | 52% | ~18,196 | **High-activity day**: heavy kitchen (afternoon/evening ≈ 1.0–1.1 kWh), laundry (afternoon ≈ 1.7 kWh) and HVAC use all day; about half are weekend days |
| 2 | 883 | 85% | ~9,863 | **Low-use weekday baseline**: low kitchen/laundry activity, HVAC mostly in the morning (≈ 3.8 kWh) |

![Baseline evaluation: metrics, centroid heatmaps and calendar profiles](figures/08_evaluation.png)

## Fine-Tuning K-Means Parameters

The tuning grid is **3 scalers × k = 2…10 × 10 seeds (0–9) = 270 runs**.
Each candidate is scored twice: in its own scaler space (*native*) and in a
common `StandardScaler` reference space (*reference*), so silhouettes are
comparable across scalers. Stability is the mean pairwise Adjusted Rand Index
(ARI) over the 10 seed runs.

| Parameter | Values tested | Effect on result |
|---|---|---|
| **Scaler** | `StandardScaler`, `MinMaxScaler`, `RobustScaler` | Standard keeps native = reference silhouette; MinMax reaches lower reference scores (0.07–0.16); **Robust inflates its own silhouette** (0.94–0.96) while the reference space gives only 0.05–0.33, so it produces no valid runs |
| **k** | 2 – 10 | Standard silhouette stays ≈ 0.21–0.22 at k = 2–3, drops at k = 4, and the smallest cluster falls below 5% from k = 5; the best valid candidate is k = 3 (reference silhouette 0.2238) |
| **Seed** | 0 – 9 | Standard stability ARI: k = 2 → 0.977, k = 3 → 0.837, k = 4 → 0.839, high k unstable (< 0.80); MinMax 0.97–1.00; Robust 1.00 but invalid |
| **init** | `k-means++` (fixed) | All runs converge in 3–34 iterations; no effect |
| **n_init** | 10 (fixed) | Results are stable across seeds; no effect |
| **max_iter** | 300 (fixed) | `n_iter` ≤ 34 ≪ 300, so no run is truncated |
| **tol** | 1e-4 (fixed) | Convergence reached in every run |
| **algorithm** | `lloyd` (fixed) | No effect |

**Validity flags.** A run is used for the tuned model only when all flags are
true:

| Flag | Rule |
|---|---|
| **converged** | `n_iter < max_iter` (300) |
| **min_ok** | `min_cluster_pct ≥ 5%` |
| **stable_ok** | `stability_ari ≥ 0.80` |
| **comparable** | `abs(silhouette_native − silhouette_ref) ≤ 0.15` |
| **valid** | all four above |

In conclusion, robust k = 2 has the highest native silhouette (0.955) and wins
the unfiltered `tuning_best_per_k.csv`, but its reference silhouette is only
0.331 (difference 0.62 > 0.15), so it is a **cross-scaler false positive** with
0 of its 90 runs valid; it is kept visible in `tuning_best_per_k.csv` and in
`figures/12_tuning_best_per_k.png` (hatched). Valid runs are standard 24,
MinMax 70 and robust 0, and selecting the best valid candidate per k by
**reference silhouette** gives the final tuned model: standard scaler, k = 3,
seed 3, reference silhouette 0.2238, stability 0.8371, smallest cluster 5.39%,
15 converged iterations and cluster sizes 924 / 411 / 76. The tuned model
reproduces the same three household behaviors as the base k = 3 clustering
(ARI 0.885), with only a few days moving between the boundaries.

![Tuning: native vs reference silhouette and valid runs per scaler × k](figures/09_tuning_scaler_k.png)

## How to Setup (Linux)

Requirements: Python 3.10+ and `unzip`.

```bash
# 1. Go to the project
cd ML-02-Clustering

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Provide the dataset
#    Download from Kaggle:
#    https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set
#    Put archive.zip in datasets/, then:
unzip datasets/archive.zip -d datasets/

# 5. Run the full pipeline
python run_all.py
```

## Expected Outcomes

- The analysis should separate three daily behaviors: a low-use weekday
  baseline, a high-activity day, and a small night-active/hot-water-heavy group.
- Valid tuning should reject the robust scaler's inflated silhouette and select
  standard scaler, k = 3, seed 3.
- The tuned model should recover the base k = 3 grouping (ARI 0.885).
- All tables and figures should regenerate from the raw dataset through
  `run_all.py`.

## Summary

K-Means groups the household's days into three main behaviors: a low-use
weekday baseline, a high-activity day, and a small night-active/hot-water-heavy
group. With k = 3, the valid tuning selection reproduces these behaviors, while
the robust scaler's high silhouette is rejected as a false positive. The final
model is standard scaler, k = 3, seed 3, and `run_all.py` regenerates every
table and figure from the raw dataset.

## References

- Project structure reference:
  <https://github.com/aproot-en/Machine-Learning/tree/main/ML-02-Clustering>
- Hebrail, G., & Berard, A. (2012). *Individual Household Electric Power
  Consumption Data Set*. UCI Machine Learning Repository.
  <https://archive.ics.uci.edu/ml/datasets/individual+household+electric+power+consumption>
- *Household Electric Power Consumption*. Kaggle.
  <https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set>
- Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel,
  O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J.,
  Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011).
  Scikit-learn: Machine Learning in Python. *Journal of Machine Learning
  Research*, 12, 2825–2830.
