# 🛍️ Customer Intelligence Platform

<p align="left">
  <a href="https://clv-deep-shah.streamlit.app" target="_blank">
    <img src="https://img.shields.io/badge/🚀%20Live%20Demo-Streamlit%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white"/>
  </a>
  <a href="https://github.com/DeepShah111/clv-prediction-engine" target="_blank">
    <img src="https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github&logoColor=white"/>
  </a>
</p>

<p align="left">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/Platform-v3.2.0-5C4DB1?style=flat-square"/>
  <img src="https://img.shields.io/badge/Dollar%20R²-0.613-brightgreen?style=flat-square"/>
  <img src="https://img.shields.io/badge/Models-14%20Supervised%20%2B%2010%20Unsupervised-orange?style=flat-square"/>
  <img src="https://img.shields.io/badge/Tests-76%20Passing-brightgreen?style=flat-square"/>
  <img src="https://img.shields.io/badge/API-FastAPI%20%2B%20Docker-009688?style=flat-square&logo=fastapi"/>
  <img src="https://img.shields.io/badge/Status-Deployed-brightgreen?style=flat-square"/>
</p>

> An end-to-end **Customer Intelligence Platform** built on the Online Retail II dataset
> (2010–2011 sheet: 541,910 order lines, 4,338 customers after cleaning).
> It combines a **Two-Stage CatBoost CLV predictor** (Dollar R² = 0.613 on 675 held-out customers)
> with **10 unsupervised methods** — K-Means, DBSCAN, GMM, Hierarchical, PCA, UMAP, t-SNE,
> Isolation Forest, a PyTorch Autoencoder and FP-Growth association rules — served through a
> 5-tab Streamlit dashboard, a FastAPI service, a Docker image and a 76-test pytest suite.
> Section 13 lists the limitations honestly, and Section 14 documents the audit that produced v3.2.0.

---

## 🚀 Live Demo

**Try the platform — no installation required:**

👉 **[https://clv-deep-shah.streamlit.app](https://clv-deep-shah.streamlit.app)**

---

## 📸 Platform Screenshots

### Tab 1 — Customer Intelligence
*One click runs the CLV model, the K-Means segment model and the Isolation Forest; SHAP explains the predicted spend amount. All 16 features are entered by hand.*

<p align="center">
  <img src="assets/ss1_overview.png" alt="Platform Overview" width="100%"/>
</p>

<p align="center">
  <img src="assets/ss2_intelligence_hero.png" alt="Intelligence Report — CLV + Segment + Anomaly" width="100%"/>
</p>

<p align="center">
  <img src="assets/ss3_shap.png" alt="SHAP Waterfall + Feature Profile" width="100%"/>
</p>

---

### Tab 2 — Segmentation Lab
*k = 2, 3, 4, 5 scored with a composite of Silhouette, Davies-Bouldin and Calinski-Harabasz. k = 2 has the highest composite score.*

<p align="center">
  <img src="assets/ss4_k_selection.png" alt="K-Selection Analysis — k=2..5" width="100%"/>
</p>

<p align="center">
  <img src="assets/ss5_segments.png" alt="UMAP Cluster Map + Segment Profiles" width="100%"/>
</p>

---

### Tab 3 — Anomaly Detection
*Isolation Forest + PyTorch Autoencoder ensemble in the offline analysis: 113 of 3,370 customers flagged (3.4%). Live single-customer scoring uses the Isolation Forest only.*

<p align="center">
  <img src="assets/ss6_anomaly.png" alt="Anomaly Detection Dashboard" width="100%"/>
</p>

---

### Tab 4 — Product Intelligence
*FP-Growth association rules on a random 25% sample of invoices: 76 rules, average lift 10.5×, 37 products with cross-sell recommendations.*

<p align="center">
  <img src="assets/ss7_crosssell.png" alt="Cross-Sell Recommendation Engine" width="100%"/>
</p>

<p align="center">
  <img src="assets/ss8_ar_plots.png" alt="Association Rules — Lift Heatmap + Top Rules" width="100%"/>
</p>

---

### Tab 5 — Batch Operations, plus the API and the tests

<p align="center">
  <img src="assets/ss9_batch.png" alt="Batch Operations" width="100%"/>
</p>

<p align="center">
  <img src="assets/ss10_fastapi.png" alt="FastAPI Swagger Docs" width="100%"/>
</p>

<p align="center">
  <img src="assets/ss11_pytest.png.jpg" alt="pytest — 76 tests passing" width="100%"/>
</p>

---

## Table of Contents

1. [What This Platform Does](#1-what-this-platform-does)
2. [Architecture Overview](#2-architecture-overview)
3. [Supervised Learning — CLV Prediction](#3-supervised-learning--clv-prediction)
4. [Unsupervised Learning — All 10 Methods](#4-unsupervised-learning--all-10-methods)
5. [Model Leaderboard](#5-model-leaderboard)
6. [Key Configuration Variables](#6-key-configuration-variables)
7. [Technical Decisions & Rationale](#7-technical-decisions--rationale)
8. [Diagnostic Plots](#8-diagnostic-plots)
9. [Repository Structure](#9-repository-structure)
10. [Quickstart](#10-quickstart)
11. [API Reference](#11-api-reference)
12. [Dataset](#12-dataset)
13. [Honest Limitations](#13-honest-limitations)
14. [Changelog — the v3.2.0 audit](#14-changelog--the-v320-audit)

---

## 1. What This Platform Does

In e-commerce, two questions drive most revenue decisions:

1. **Which customers will spend the most in the next 90 days?** → Supervised CLV prediction
2. **Which customers are behaving unusually or buying together?** → Unsupervised intelligence

This platform answers both in one system where every model feeds a single customer view.

| Business Question | Model | Output |
|---|---|---|
| How much will this customer spend in 90 days? | Two-Stage CatBoost | Dollar CLV + an indicative ±15% range |
| What type of customer are they? | K-Means (with DBSCAN, GMM, Hierarchical for comparison) | Segment name + cluster profile |
| Is this customer behaving unusually? | Isolation Forest (+ Autoencoder in the offline analysis) | Anomaly score [0–1] + risk flags |
| What should we recommend alongside a product? | FP-Growth association rules | Top-5 cross-sell recommendations |
| Which customers in a file are worth the most? | Batch scoring | CSV with CLV, tier, segment and optional anomaly score |

---

## 2. Architecture Overview

```
Raw CSV (Online Retail II, 2010–2011 sheet — 541,910 order lines)
        │
        ▼
┌─────────────────────────────────────────────────────┐
│                 data_ingestion.py                   │
│  Schema validation · NaN audit · Returns exclusion  │
│  Deduplication · TotalAmount = Qty × Price (f64)    │
└────────────────────────┬────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────┐
│               feature_engineering.py                │
│                                                     │
│  Single split date:  max_date − 90 days             │
│  ├── RFM features (lifetimes definitions)           │
│  ├── Behavioural features (Return_Rate uses only    │
│  │   invoices before the split date)                │
│  ├── BG/NBD + Gamma-Gamma (train only)              │
│  ├── Leakage-aware Monetary_Percentile              │
│  └── 16-feature hybrid output                       │
└──────────────┬──────────────────┬───────────────────┘
               │                  │
               ▼                  ▼
┌──────────────────────┐   ┌──────────────────────────────┐
│     modeling.py      │   │       segmentation.py         │
│                      │   │  K-Means · DBSCAN · GMM       │
│  14 models compared  │   │  Hierarchical · PCA           │
│  (same CV folds for  │   │  UMAP · t-SNE                 │
│  every model)        │   │  richer_segmentation.py       │
│  Champion:           │   │  (k = 2..5 composite score)   │
│  Two-Stage CatBoost  │   │                               │
│  Dollar R² = 0.613   │   │        anomaly.py             │
│                      │   │  Isolation Forest             │
│    evaluation.py     │   │  PyTorch Autoencoder          │
│  SHAP + LIME         │   │                               │
│  8 diagnostic plots  │   │    association_rules.py       │
│                      │   │  FP-Growth · 76 rules         │
└──────────────────────┘   └──────────────────────────────┘
               │                  │
               └────────┬─────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────┐
│              streamlit_app.py  (v3.2.0)             │
│  Tab 1 — Customer Intelligence                      │
│  Tab 2 — Segmentation Lab                           │
│  Tab 3 — Anomaly Detection                          │
│  Tab 4 — Product Intelligence                       │
│  Tab 5 — Batch Operations                           │
└──────────────────────────┬──────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────┐
│                api/main.py (FastAPI v1.1.0)         │
│  POST /predict-clv · POST /segment-customer         │
│  POST /detect-anomaly · GET /health                 │
└─────────────────────────────────────────────────────┘
```

---

## 3. Supervised Learning — CLV Prediction

### Why a Two-Stage Hurdle Model?

Retail CLV data has two structural problems that break standard regression:

| Problem | Impact | Solution |
|---|---|---|
| **Zero inflation** | 302 of 675 test customers (44.7%) spend $0 in the window. A plain regressor learns to predict a small value for everyone. | Stage 1 binary classifier separates likely spenders from non-spenders |
| **Heavy-tailed revenue** | The 20% of customers ranked highest by the model hold 64% of test-period revenue, so errors on large customers dominate the business impact. | Stage 2 regressor trained on spenders only, with whale-detection features |

```
Stage 1:  P(customer will spend > $0 in next 90 days)     [CatBoost Classifier]
Stage 2:  E[log1p(spend) | spend > 0]                     [CatBoost Regressor]

Final:    E[spend] = P(spend>0) × expm1(E[log1p(spend)|spend>0])
                     ↑ dollar-space combination
```

### The 16 Features

The last column is the Stage 2 (spend amount) CatBoost feature importance, in %.

| Feature | Category | What It Captures | Importance |
|---|---|---|---|
| `Recency` | Core RFM | Days between first and last purchase (lifetimes definition) | 4.9 |
| `Frequency` | Core RFM | Number of repeat-purchase days | 3.2 |
| `Monetary` | Core RFM | Average value of repeat purchases | 6.2 |
| `Prob_Pred_Txn` | BG/NBD | Expected transactions in the next 90 days | 8.5 |
| `Prob_Pred_Val` | Gamma-Gamma | Expected average order value | 6.1 |
| `Prob_Alive` | BG/NBD | P(customer has not permanently churned) | 1.6 |
| `Interpurchase_Std` | Behavioural | Consistency of purchase timing | 3.1 |
| `Purchase_Rate` | Behavioural | Purchases per day | 7.9 |
| `Days_Since_Purchase` | Behavioural | Days since last transaction | 5.7 |
| `Revenue_Per_Day` | Behavioural | Order value per active day | 5.0 |
| `Unique_Products` | Behavioural | Breadth of product engagement | 4.3 |
| `Visit_Diversity` | Behavioural | Unique purchase dates (closely related to Frequency) | 4.4 |
| `Avg_Basket_Size` | Behavioural | Average items per order | 10.3 |
| `Return_Rate` | Behavioural | Share of invoices that were returns (before the split date only) | 3.0 |
| `Monetary_Percentile` | Whale Detection | Customer tier rank against the training distribution | 4.9 |
| `Max_Single_Order` | Whale Detection | Largest single invoice value | 21.1 |

---

## 4. Unsupervised Learning — All 10 Methods

### Customer Segmentation (7 methods)

| Method | Purpose | Key Output |
|---|---|---|
| **K-Means** (primary) | Customer segmentation | k = 2 — High-Value vs Regular Customers |
| **DBSCAN + Optuna** | Noise-aware clustering | 2 clusters, 0.9% noise points |
| **GMM** | Probabilistic soft clustering | Cluster membership probabilities |
| **Hierarchical** | Dendrogram analysis | Visual cluster hierarchy |
| **PCA** | Dimensionality reduction | 7 components, 97.0% variance explained |
| **UMAP** | 2D non-linear visualisation | Cluster separation map |
| **t-SNE** | 2D manifold visualisation | Local structure preservation |

**K-Selection Results** — k = 2..5 scored with a composite (`richer_segmentation.py` run):

| k | Silhouette | Davies-Bouldin | Calinski-H | Composite | |
|---|---|---|---|---|---|
| **2** | **0.4954** | **1.2457** | **1,461** | **0.7539** | ◄ highest composite |
| 3 | 0.3599 | 1.2475 | 1,265 | 0.2022 | |
| 4 | 0.3237 | 1.2103 | 1,220 | 0.1434 | |
| 5 | 0.3089 | 1.1332 | 1,196 | 0.2500 | |

Composite score = 50% Silhouette + 25% inverted Davies-Bouldin + 25% Calinski-Harabasz, each rescaled
across the k values tested. Silhouette falls from 0.50 to 0.31 as k grows. A silhouette of about 0.5 means moderately
separated groups, not sharply separated ones.

**Segment names are derived from the cluster profile** (the cluster with the higher average predicted CLV is
"High-Value Customers"), never from the arbitrary cluster number.

**Segment Business Summary** (675 test customers, `customer_segments.csv`):

| Segment | N | Avg predicted CLV | Total predicted CLV | Share |
|---|---|---|---|---|
| High-Value Customers | 114 | $2,169.04 | $247,271 | **71.7%** |
| Regular Customers | 561 | $173.80 | $97,503 | 28.3% |

About 17% of test customers carry about 72% of the predicted 90-day CLV. (The k-selection table comes from
a separate K-Means run, which puts 117 customers in the high-value group; the two runs differ by three customers.)

### Anomaly Detection (2 models)

| Model | Architecture | Role |
|---|---|---|
| **Isolation Forest** | 200 trees, contamination = 5% | Primary scorer — fast, no distributional assumptions. **The only model used for live scoring** |
| **PyTorch Autoencoder** | Encoder 12→64→32→16→8, Decoder 8→16→32→64→12 | Reconstruction-error scorer, used in the offline analysis |

**Ensemble (offline analysis):** `score = 0.45 × IF_score + 0.55 × AE_score`. Both scores are scaled to [0, 1] with
min/max values saved at training time (the autoencoder errors are clipped at the 99th percentile first).

**Business flags:**
- `is_anomaly` — combined score > 0.50
- `is_high_return` — Return_Rate > 0.30 AND score > 0.40
- `is_whale_anomaly` — Monetary_Percentile > 0.90 AND anomaly
- `is_suspicious` — high return AND anomaly AND purchased within the last 30 days

**Results:** 113 of 3,370 customers flagged (3.4%): 72 whale anomalies, 56 high-return, 12 suspicious.
72 of the 113 flagged customers are top-decile spenders, so the detector mostly finds very large customers.
There are no fraud labels, so this is an unsupervised screening tool, not a validated fraud detector.

### Market Basket Analysis (1 method)

| Method | Algorithm | Output |
|---|---|---|
| **FP-Growth** | mlxtend `fpgrowth` + co-occurrence fallback | 76 association rules, 37 products with recommendations |

**Key metrics:** average lift 10.52× | max lift 23.81× | min support 2% | min confidence 20% | min lift 1.1.
Computed on a **random 25% sample of invoices** (132,497 of 541,910 order lines), spread over the whole year.
The strongest pairs are mostly colour or design variants of the same product family (for example the Regency
teacup-and-saucer sets), which is typical of retail data.

Per-segment rules: High-Value Customers 337 rules, Regular Customers 41 rules. These are learned only from the
invoices of the 675 test customers in the segment table, so treat them as indicative.

---

## 5. Model Leaderboard

### CLV Prediction — Full Leaderboard (v2.5.0, before hyperparameter tuning)

All models are scored on the **same shuffled, stratified 5-fold split**. Ranked by cross-validated MAE on the
log scale. Dollar metrics are on the 675 test customers.

| Model | CV MAE (log) | Dollar R² | Dollar MAE | WAPE |
|:---|:---:|:---:|:---:|:---:|
| 🥇 **Two-Stage CatBoost (Champion)** | **2.167** | **0.578** | **$484** | **70.1%** |
| Two-Stage Random Forest | 2.186 | 0.576 | $483 | 70.0% |
| Two-Stage XGBoost | 2.266 | 0.462 | $527 | 76.3% |
| † Weighted Ensemble | — | 0.568 | $478 | 69.3% |
| Two-Stage LightGBM | 2.421 | 0.229 | $590 | 85.4% |
| XGBoost | 2.460 | 0.252 | $533 | 77.3% |
| CatBoost | 2.462 | 0.455 | $515 | 74.6% |
| Random Forest | 2.473 | 0.510 | $507 | 73.5% |
| Linear Regression | 2.482 | −18.94 | $989 | 143.4% |
| Ridge (L2) | 2.483 | −18.94 | $992 | 143.7% |
| ElasticNet | 2.506 | −16.67 | $1,083 | 156.9% |
| LightGBM | 2.518 | 0.103 | $575 | 83.2% |
| * BTYD Statistical Baseline | 2.656 | 0.479 | $515 | 74.7% |
| * Naive Mean Baseline | 3.126 | −0.112 | $686 | 99.4% |

`*` Reference baselines — ineligible for champion selection
`†` No independent CV — excluded from champion selection

The champion is the eligible model with the lowest CV MAE (Dollar R² must also exceed 0.10). Two-Stage CatBoost and
Two-Stage Random Forest are within one standard deviation of each other (CV std about 0.06–0.09), so their ranking is
not decisive. Cross-validation favours the two-stage models over the best single-stage model (2.17 vs 2.46).

### Champion — Final Test-Set Report (after tuning)

```
Champion: Two-Stage (CatBoost) | Test customers: 675

DOLLAR-SCALE (business reporting):
  R²    :  0.6129
  MAE   :  $465.27
  RMSE  :  $1,213.83
  WAPE  :  67.41%
  SMAPE :  88.52%

LOG-SCALE:
  R²    : -0.0918   (negative by construction, see Section 13)

Avg predicted spend: $510.78 | Avg actual spend: $690.22
Business lift: the top 10% of customers by predicted spend capture 53% of revenue, the top 20% capture 64%.
```

### Performance by Customer Group (test set)

| Group | N | Dollar MAE | R² | Avg actual | Avg predicted |
|---|---|---|---|---|---|
| Top 20% spenders | 76 | $2,113 | 0.42 | $4,007 | $2,431 |
| Mid spenders | 236 | $432 | −2.14 | $647 | $456 |
| Low spenders | 61 | $148 | −12.53 | $142 | $161 |
| Zero-spend customers | 302 | $141 | — | $0 | $141 |
| **All customers** | **675** | **$465** | **0.61** | **$690** | **$511** |

### Segmentation Leaderboard

| Model | Silhouette | Notes |
|---|---|---|
| DBSCAN (excl. noise) | 0.7261 | 2 clusters, 0.9% noise, cannot assign new customers |
| Hierarchical | 0.5698 | k = 2, cannot assign new customers |
| **K-Means** | **0.4953** | k = 2 ← used in the app and API (Davies-Bouldin 1.271, Calinski-Harabasz 1,409) |
| GMM | 0.3463 | k = 2 |

K-Means is the deployed model because it can assign a segment to a new customer from its saved centres; DBSCAN and
Hierarchical clustering cannot. Silhouette is computed on the 7 PCA components.

### Anomaly Detection Leaderboard (offline analysis)

| Model | Mean Score | Flagged | % Flagged |
|---|---|---|---|
| Isolation Forest | 0.1912 | 148 | 4.4% |
| Autoencoder | 0.1052 | 102 | 3.0% |
| **Ensemble (Combined)** | **0.1439** | **113** | **3.4%** |

---

## 6. Key Configuration Variables

### `src/config.py` — Global Constants

```python
RANDOM_SEED   = 42        # Reproducibility seed for all models
SPLIT_DAYS    = 90        # Prediction window in days
                          # ↑ increase for longer-term CLV (e.g. 180 = 6-month CLV)
                          # ↓ decrease for shorter-term (e.g. 30 = monthly)

MODEL_VERSION = "2.5.0"   # Bump when retraining
```

### `src/modeling.py` — CLV Model Tuning

```python
LOG_PRED_MAX    = 12.0    # Clips log-scale predictions
                          # expm1(12.0) = $162,754 max predicted CLV

CHURN_THRESHOLD = 0.50    # Stage 1 classifier threshold
                          # ↓ lower → more customers predicted as spenders
                          # ↑ raise → stricter classification
```

`src/cv_utils.py` builds one set of shuffled, stratified (zero vs non-zero spend) folds that every model uses.

### `src/segmentation.py` — Clustering Tuning

```python
K_MIN, K_MAX = 2, 10             # k values tested for K-Means

EXTENDED_COLS = [                # 10 of the 16 features are used for clustering
    'Recency', 'Frequency', 'Monetary',
    'Days_Since_Purchase', 'Purchase_Rate',
    'Unique_Products', 'Avg_Basket_Size',
    'Return_Rate', 'Max_Single_Order',
    'Monetary_Percentile',
]

# PCA keeps enough components for 95% of the variance: fit_pca(..., variance_threshold=0.95)
```

Segment names come from `src/segment_utils.name_clusters`, which ranks clusters by average predicted CLV.

### `src/anomaly.py` — Anomaly Detection Tuning

```python
IF_CONTAMINATION     = 0.05   # Expected fraction of anomalies for the Isolation Forest
IF_N_ESTIMATORS      = 200    # More trees = more stable scores (slower)
AE_EPOCHS            = 100    # Autoencoder training epochs
AE_BOTTLENECK_DIM    = 8      # Compressed representation size

WEIGHT_IF            = 0.45   # Isolation Forest ensemble weight
WEIGHT_AE            = 0.55   # Autoencoder ensemble weight

ANOMALY_SCORE_THRESHOLD  = 0.50   # Score above this → flagged as anomaly
RETURN_RATE_THRESHOLD    = 0.30   # Return rate above this → high-return flag
HIGH_RETURN_SCORE_MIN    = 0.40   # High-return also needs a score above this
```

The training min/max used to scale the scores are saved in the bundle (`bundle["norm"]`) and reused at inference.

### `src/association_rules.py` — Rules Tuning

```python
MIN_SUPPORT     = 0.02    # A product set must appear in at least 2% of baskets
MIN_CONFIDENCE  = 0.20    # The rule must hold at least 20% of the time
MIN_LIFT        = 1.10    # Must be 10% above random
```

### `src/richer_segmentation.py` — K-Selection

```python
# run_richer_segmentation(..., k_range=[2, 3, 4, 5])   # k values evaluated
# Composite score: 50% Silhouette + 25% Davies-Bouldin + 25% Calinski-Harabasz
```

### `streamlit_app.py` and `api/main.py`

```python
SEGMENT_P20 = 150.0     # Dollar boundary Low → Mid
SEGMENT_P80 = 1_200.0   # Dollar boundary Mid → Whale
                         # Fixed business cut-offs, not re-derived when the model is retrained
```

API environment variables (all optional):

| Variable | Effect |
|---|---|
| `CLV_API_KEY` | If set, the three POST endpoints require the header `X-API-Key` |
| `CLV_ALLOWED_ORIGINS` | Comma-separated list of browser origins allowed by CORS (default `*`) |
| `CLV_BASE_DIR` | Project root that contains `artifacts/` |

---

## 7. Technical Decisions & Rationale

### Dollar-Space vs Log-Space Combination

The Two-Stage combination happens in **dollar space**, not log space:

```python
# CORRECT — dollar space
E[spend] = P(spend>0) × expm1(E[log1p(spend)|spend>0])

# WRONG — log space (an earlier version of this project)
# This compressed every prediction by the exponent of the probability
```

In an earlier version, switching to the dollar-space combination reduced SMAPE from 126% to 82%.

### Leakage-Aware Features

- `Monetary_Percentile` ranks test customers against the **training** distribution (`np.searchsorted`), not against the combined data.
- `Return_Rate` is computed only from invoices **before** the split date, and its customer IDs are converted exactly like the cleaned data's (float → Int64 → text) so the join actually matches.

### BTYD on Uncapped Data

BG/NBD and Gamma-Gamma are fitted on **uncapped** transaction data. Capping happens after BTYD feature extraction.
Fitting on capped data would underestimate `Prob_Pred_Txn` for wholesale buyers, the customers with the highest CLV.

### Temporal Design

```python
split_date = max_date − SPLIT_DAYS     # single anchor date: 10 Sep 2011 for this data
features   = built from transactions before split_date
target     = spend between split_date and the end of the data (10 Sep – 9 Dec 2011)
```

Features never use transactions after the split date. Customers are then split 80/20 (stratified on zero vs non-zero
spend) into train and test. See Section 13 for what this validation does and does not show.

### Fair Model Comparison

Every model, single-stage and two-stage, is cross-validated on the **same shuffled, stratified folds**
(`src/cv_utils.py`). Earlier versions used unshuffled folds for single-stage models while the training rows were ordered
by spend group, which made the comparison unfair.

### Champion Selection Criterion

```python
# Eligible if: not a baseline, has independent CV, Dollar R² > 0.10
eligible = (~model.isin(BASELINES)) & (Dollar_R2 > 0.10)
champion = eligible_models.sort_values('cv_mae').iloc[0]
```

The Dollar R² floor prevents selecting a model that wins on log-MAE but is economically useless.

### Anomaly Score Scaling

The autoencoder reconstruction errors contain extreme outliers. They are clipped at the 99th percentile before
min-max scaling, and the training min/max (and the clip value) are saved in the bundle. The API and dashboard use the
saved values, so a single customer is scaled the same way as in training.

### Segment Naming

K-Means numbers its clusters arbitrarily, so a fixed `{0: "Champions", 1: "Loyal"}` dictionary can attach the wrong name
to a cluster after retraining. Names are now derived from each cluster's average predicted CLV.

---

## 8. Diagnostic Plots

All plots are saved to `artifacts/graphs/` and displayed in the Streamlit app.

| Plot | File | Description |
|---|---|---|
| Accuracy Check | `accuracy_check.png` | Actual vs predicted on dollar and log scale |
| Business Lift | `business_lift.png` | Gain chart — top 10% captures 53% of revenue, top 20% captures 64% |
| Feature Importance | `feature_importance.png` | Stage 1 + Stage 2 importance |
| Residual Analysis | `residual_analysis.png` | Error distribution + heteroscedasticity |
| SHAP Summary | `shap_summary.png` | Beeswarm for customers predicted to spend |
| SHAP Waterfall Whale | `shap_waterfall_whale_customer.png` | Highest-spend customer breakdown |
| SHAP Waterfall Mid | `shap_waterfall_mid-spender.png` | Median customer breakdown |
| SHAP Waterfall Low | `shap_waterfall_low_spender.png` | Low-spend customer breakdown |
| Calibration Curve | `calibration_curve.png` | Stage 1 classifier calibration |
| Elbow + Silhouette | `seg_elbow_silhouette.png` | k selection |
| UMAP Clusters | `seg_umap.png` | 2D cluster map |
| CLV Heatmap | `seg_clv_heatmap.png` | Segment × CLV tier cross-tabulation |
| Cluster Profiles | `seg_cluster_profiles.png` | Segment average ÷ all-customer average, per feature |
| Dendrogram | `seg_dendrogram.png` | Hierarchical clustering tree |
| 3D RFM Scatter | `seg_rfm_3d.png` | Recency / Frequency / Monetary 3D view |
| PCA Scree | `seg_pca_variance.png` | Variance explained per component |
| DBSCAN Map | `seg_dbscan_map.png` | Core points vs noise points |
| Anomaly Scores | `anomaly_score_distribution.png` | Score histogram + threshold |
| Anomaly Features | `anomaly_feature_importance.png` | Permutation importance for the Isolation Forest |
| Anomaly UMAP | `anomaly_umap.png` | UMAP coloured by anomaly score |
| Return Flags | `anomaly_return_flags.png` | Return rate vs anomaly score |
| AR Support/Confidence | `ar_support_confidence.png` | Rule quality scatter |
| AR Lift Heatmap | `ar_lift_heatmap.png` | Top 15 product pair lift matrix |
| AR Top Rules | `ar_top_rules_bar.png` | Top 20 rules by lift |
| AR Segment Comparison | `ar_segment_comparison.png` | High-Value vs Regular Customers rules |
| K Comparison | `rs_k_comparison.png` | Metrics across k = 2..5 |
| Segment Profiles v2 | `rs_segment_profiles.png` | Standardised heatmap |
| CLV by Segment | `rs_clv_by_segment.png` | Boxplot per segment |
| Revenue Treemap | `rs_revenue_treemap.png` | Share of predicted CLV per segment |

---

## 9. Repository Structure

```
clv-prediction-engine/
│
├── api/
│   ├── __init__.py
│   └── main.py                    # FastAPI — 4 endpoints
│
├── artifacts/
│   ├── graphs/                    # Diagnostic plots + result CSVs
│   └── models/
│       ├── clv_champion_bundle.pkl
│       ├── segmentation_bundle.pkl
│       ├── richer_seg_bundle.pkl
│       ├── anomaly_bundle.pkl     # Isolation Forest + scaler (autoencoder removed for deployment)
│       └── association_rules_bundle.pkl
│
├── assets/                        # README screenshots
│
├── notebooks/
│   ├── main_execution.ipynb       # CLV pipeline
│   └── segmentation.ipynb         # Segmentation + anomaly + association rules
│
├── src/
│   ├── __init__.py
│   ├── config.py                  # All constants — edit here first
│   ├── data_ingestion.py          # Schema validation + cleaning
│   ├── feature_engineering.py     # 16-feature hybrid build
│   ├── feature_utils.py           # Return_Rate helper (unit-tested)
│   ├── cv_utils.py                # Shared cross-validation folds
│   ├── modeling.py                # 14-model comparison + MLflow
│   ├── evaluation.py              # SHAP + LIME + 8 plots
│   ├── segmentation.py            # 7 clustering / embedding methods
│   ├── segment_utils.py           # Profile-based segment naming
│   ├── richer_segmentation.py     # k = 2..5 composite scoring
│   ├── anomaly.py                 # Isolation Forest + PyTorch Autoencoder
│   ├── anomaly_utils.py           # Flags + saved-scale normalisation (unit-tested)
│   └── association_rules.py       # FP-Growth + recommendation lookup
│
├── tests/
│   ├── test_pipeline.py           # Contract tests of the bundles and the API
│   ├── test_feature_engineering.py
│   ├── test_cv_utils.py
│   ├── test_anomaly_utils.py
│   ├── test_segment_utils.py
│   └── test_association_rules.py
│
├── .dockerignore
├── .gitignore
├── Dockerfile                     # Multi-stage build for the API
├── docker-compose.yml
├── pytest.ini
├── requirements.txt               # Streamlit Cloud (dashboard)
├── requirements-api.txt           # API runtime, pinned to the versions that built the models
├── requirements-app.txt           # + dashboard
├── requirements-dev.txt           # + tests
├── requirements-train.txt         # + training / Colab libraries
├── streamlit_app.py               # 5-tab dashboard v3.2.0
└── README.md
```

---

## 10. Quickstart

### 🌐 Option A — Live App (No Installation)

Visit **[https://clv-deep-shah.streamlit.app](https://clv-deep-shah.streamlit.app)** in your browser.

---

### ☁️ Option B — Google Colab (training)

**1. Upload the project to Google Drive:**
```
MyDrive/clv-prediction-engine/
├── src/
├── notebooks/
├── data/online_retail_II.csv      # the 2010–2011 sheet exported as CSV
└── requirements-train.txt
```

**2. Open `notebooks/main_execution.ipynb` in Colab and install the libraries (first session only):**
```python
!pip install lifetimes xgboost lightgbm catboost shap mlflow lime --quiet
!pip install mlxtend squarify umap-learn optuna --quiet
!pip install torch --index-url https://download.pytorch.org/whl/cpu --quiet
```

**3. Set the environment, then run all cells.** The pipeline saves all artifacts to Drive.
```python
import os
os.environ["CLV_BASE_DIR"] = "/content/drive/MyDrive/clv-prediction-engine"
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"     # needed by recent MLflow versions
```

**4. Open `notebooks/segmentation.ipynb`** for segmentation, anomaly detection and association rules.
The association-rule step is slow on the full file; the published run used a random 25% sample of invoices.

---

### 💻 Option C — Local (VS Code)

Use **Python 3.11**. The pinned libraries are the exact versions that built the saved models.

```bash
git clone https://github.com/DeepShah111/clv-prediction-engine.git
cd clv-prediction-engine

python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt

streamlit run streamlit_app.py                     # dashboard
uvicorn api.main:app --reload --port 8000          # API
pytest tests -q                                    # tests
```

Training needs the dataset at `data/online_retail_II.csv` and the extra libraries in `requirements-train.txt`
(it was run in Colab).

### 🐳 Option D — Docker (API)

```bash
docker build -t clv-platform .
docker run -p 8000:8000 clv-platform

# optional API key
docker run -p 8000:8000 -e CLV_API_KEY=change-me clv-platform

# or with docker compose
docker compose up --build
```

---

## 11. API Reference

The FastAPI service serves all three models. Auto-generated docs at `http://localhost:8000/docs`.

- Field names are case-sensitive; **unknown or invalid fields return HTTP 422**.
- Features you do not send are filled with typical default values, so a request with three fields mostly describes a
  "default customer". Nothing is derived from the fields you do send.
- If `CLV_API_KEY` is set, the POST endpoints need the header `X-API-Key`.

### `GET /health`
Status of all model bundles. Answers **HTTP 503** with `"status": "degraded"` if any model failed to load.
```json
{
  "status": "healthy",
  "api_version": "1.1.0",
  "models": {
    "clv":          {"loaded": true, "version": "2.5.0", "model": "TwoStageRegressor"},
    "segmentation": {"loaded": true, "version": "1.1.0", "optimal_k": 2},
    "anomaly":      {"loaded": true, "version": "1.0.0"}
  }
}
```

### `POST /predict-clv`
90-day CLV prediction, an indicative ±15% range (not a statistical interval) and the value tier.
```json
// Request
{"Recency": 90, "Frequency": 12, "Monetary": 850}

// Response (the other 13 features are defaults)
{
  "predicted_clv_90d": 197.24,
  "clv_low": 167.66,
  "clv_high": 226.83,
  "segment": "💰 Mid",
  "segment_key": "mid",
  "log_prediction": 5.289487,
  "model_version": "2.5.0",
  "features_used": { "...": "all 16 values the model saw" }
}
```

### `POST /segment-customer`
K-Means cluster assignment and segment name.
```json
// Request
{"Recency": 180, "Frequency": 8, "Monetary": 450}

// Response
{
  "cluster_id": 0,
  "segment_name": "Regular Customers",
  "silhouette_score": 0.4953,
  "optimal_k": 2,
  "feature_profile": { "...": "the customer's own values for the clustering features" },
  "model_version": "1.1.0"
}
```

### `POST /detect-anomaly`
Isolation Forest anomaly score, risk level and flags.
```json
// Request
{"Recency": 10, "Return_Rate": 0.9, "Monetary": 50, "Monetary_Percentile": 0.95}

// Response
{
  "anomaly_score": 0.529,
  "if_score": 0.529,
  "risk_level": "🟡 Medium",
  "is_anomaly": true,
  "is_high_return": true,
  "flags": {
    "is_anomaly": true,
    "is_high_return": true,
    "is_whale": true,
    "is_suspicious": false
  },
  "model_version": "1.0.0"
}
```

`anomaly_score` and `if_score` are identical because live scoring uses the Isolation Forest only.

---

## 12. Dataset

**Online Retail II — UCI Machine Learning Repository** (the "Year 2010–2011" sheet)

| Property | Value |
|---|---|
| Source | [UCI ML Repository](https://archive.ics.uci.edu/dataset/502/online+retail+ii) |
| Raw rows | 541,910 order lines |
| After cleaning | 387,847 order lines, 18,532 invoices |
| Unique customers | 4,338 after cleaning (4,372 before) |
| Date range | 1 December 2010 – 9 December 2011 |
| Split date | 10 September 2011 (the 90-day prediction window is 10 Sep – 9 Dec 2011, which includes the holiday peak) |
| Customers modelled | 3,370 with purchases before the split date: 2,695 train, 675 test |
| Geography | UK-based online retailer |
| Target | Aggregate spend in the 90-day prediction window |

**Cleaning decisions:**

| Decision | Rationale |
|---|---|
| Drop missing Customer ID | About 25% of raw rows — transactions with no customer history |
| Exclude negative Quantity | Returns — captured in the `Return_Rate` feature instead |
| Exclude zero/negative Price | Internal adjustments, not revenue events |
| Deduplicate on `[Invoice, StockCode, CustomerID, Date]` | The data contains duplicate rows that inflate Frequency |
| Cast Customer ID: `float → Int64` | The raw CSV stores IDs as floats because of NaN rows — a naive cast produces `'12345.0'` |
| Price dtype: `float64` | `float32` introduces precision errors that accumulate across rows |

---

## 13. Honest Limitations

### Validation design
Customers are split into train and test **inside one time window** (features before 10 Sep 2011, target 10 Sep – 9 Dec 2011).
This is not a walk-forward test on a later period, and the single target window contains the holiday peak, so the
results may not carry over to a quiet quarter. With about 3,400 modelled customers, results are sensitive to the split.

### The model under-predicts
Average predicted spend is $511 against an actual $690 (−26%). The largest customers are under-predicted most: the top 20%
average $2,431 predicted against $4,007 actual. Zero-spend customers still receive an average prediction of $141, so
Stage 1 does not separate non-spenders cleanly.

### Why log R² is negative (−0.092) although Dollar R² is 0.613
The Two-Stage model assigns exactly $0 to a large share of customers, so on the log scale it diverges from the log-scale
mean. Dollar R² is the economically meaningful metric.

### Mid and Low spenders have negative R²
Mid (R² = −2.14) and Low (R² = −12.53) spenders sit in narrow value ranges, where R² is harsh, and their RFM profiles overlap
with non-spenders. Engagement data (email opens, site visits) would help.

### `Return_Rate` adds little
After the fix (Section 14) the feature is genuinely populated, but it is the 15th of 16 features by importance (3.0%).
Do not read the improvement from 0.581 to 0.613 as an effect of this feature; hyperparameter tuning also moves the number.

### The CLV "range" is not a confidence interval
The dashboard and API show a fixed ±15% band around the prediction. It communicates rough magnitude, not calibrated uncertainty.

### Features are inputs, not derived
The dashboard asks for all 16 features and the API fills missing ones with typical defaults. Nothing is computed from a
customer's transaction history at serving time, so predictions are only as realistic as the inputs.

### Live anomaly scoring is Isolation Forest only
The autoencoder is used in the offline analysis but is not part of the deployed bundle (pickled PyTorch models were not
portable across environments). The 72 whale anomalies out of 113 flagged show that the detector mostly finds very large
customers; there are no fraud labels to validate it.

### Association rules
Rules come from a random 25% sample of invoices. Per-segment rules use only the 675 test customers' invoices. The
strongest pairs are mostly variants of the same product family.

### Segments
k = 2 has the highest composite score, with a silhouette of about 0.50 — moderately separated groups, not a sharp split.
Tier boundaries ($150 / $1,200) are fixed business cut-offs.

### Dataset scale
About 3,400 modelled customers over one year. Results should be re-validated on more customers and a longer history.

### Reproducibility
Models were trained in Google Colab (Python 3.13). The deployed environment pins the library versions that built them
(scikit-learn 1.6.1, pandas 2.2.3, numpy 2.4.6, catboost 1.2.10) and the tests run on Python 3.11.

### What's Next

| Extension | Expected Impact |
|---|---|
| Walk-forward validation over several time windows | A realistic estimate of future accuracy |
| Compute features from raw transaction history at serving time | Removes the "features are inputs" limitation |
| Assign segments to all customers, not only the test set | More data for per-segment association rules |
| Conformal prediction intervals | Calibrated ranges instead of the fixed ±15% band |
| Engagement feature augmentation | Addresses low-spender error and zero-spend false positives |
| Authentication, rate limiting and a containerised dashboard | Production hardening |
| Temporal drift monitoring (PSI/KL) | Alert when the prediction distribution shifts from training |

---

## 14. Changelog — the v3.2.0 audit

A line-by-line audit of the project found and fixed the following. Each fix has a test or a re-run behind it.

| Area | Problem found | Fix |
|---|---|---|
| Features | `Return_Rate` was zero for every customer (customer-ID type mismatch) and could see invoices after the split date | IDs aligned; only invoices before the split date are used; unit test added |
| Model comparison | Single-stage models were cross-validated on unshuffled folds while training rows were ordered by spend group | One shared shuffled, stratified fold set for every model; the CV gap between two-stage and single-stage models shrank from about 3.0 vs 2.2 to 2.46 vs 2.17 |
| Anomaly detection | The whale flag compared a 0–1 percentile with 90 and could never fire; the "suspicious" flag used the wrong column; scores were min-max scaled on whichever batch was scored | Corrected flags; training min/max saved in the bundle and reused at inference |
| Segmentation | Names came from a fixed dictionary by cluster number; no customer IDs; CSVs not saved by the pipeline | Names derived from cluster profile; IDs carried through; CSVs saved by the pipeline |
| Association rules | Segment link silently failed; recommendation file overwrote the source product; fallback miscounted pairs; data was the first 400,000 rows | Fixed; run on a random 25% sample of invoices across the whole year |
| API | Mistyped fields were silently ignored; errors leaked internals; `/health` answered 200 when degraded; no authentication option | Strict schemas (422), generic errors with server-side logging, 503 on a degraded service, optional API key |
| Dashboard | Report vanished when a slider moved; failures looked like "Low risk"; stale typed numbers | Session state; failures shown as "Unknown"; numbers computed from the saved files |
| Tests | Several tests could never fail; a broken API fixture skipped silently | Real assertions, validation and security tests, a fixture that fails loudly; 76 tests |
| Packaging | Unpinned, incomplete requirements; scikit-learn version mismatch with the saved models | Pinned and split requirement files; Docker image built from the API requirements |

---

<p align="center">
  Built as a portfolio project demonstrating end-to-end ML engineering — <br/>
  supervised + unsupervised learning, a deployed dashboard, a REST API, containerisation and testing.<br/><br/>
  <a href="https://clv-deep-shah.streamlit.app">🚀 Live Demo</a>
  &nbsp;|&nbsp;
  <a href="https://github.com/DeepShah111/clv-prediction-engine">📁 GitHub</a>
</p>