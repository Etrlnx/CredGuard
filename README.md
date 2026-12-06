# CredGuard: Credit Card Fraud Risk Intelligence

> An end-to-end credit card fraud detection pipeline that decides **approve / step-up / decline** by **financial cost**, not accuracy, balancing money lost to fraud against friction for genuine customers, and tells analysts **why** each transaction was flagged.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-17-4169E1?logo=postgresql&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Model-EB5B2C)
![MLflow](https://img.shields.io/badge/MLflow-Tracking-0194E2?logo=mlflow&logoColor=white)
![SHAP](https://img.shields.io/badge/SHAP-Explainability-8A2BE2)
![Status](https://img.shields.io/badge/Status-v1%20MVP%20complete-brightgreen)

**Status:** v1 (MVP) is complete: ingest, features, models, cost-based decision policy, explanations and batch scoring all run end to end. Every result below was measured once on a held-out test period (June-December 2020) after all choices had been made on a separate validation period.

---

## Table of Contents

1. [Key Results](#1-key-results)
2. [Business Problem](#2-business-problem)
3. [Solution Overview](#3-solution-overview)
4. [Architecture](#4-architecture)
5. [Pipeline](#5-pipeline)
6. [Results](#6-results)
7. [Recommended Decision Strategy](#7-recommended-decision-strategy)
8. [Tech Stack and Roadmap](#8-tech-stack-and-roadmap)
9. [Design Decisions and Trade-offs](#9-design-decisions-and-trade-offs)
10. [Quickstart](#10-quickstart)
11. [Repository Structure](#11-repository-structure)
12. [Limitations](#12-limitations)
13. [Version History](#13-version-history)

---

## 1. Key Results

Held-out test set: 555,719 transactions, June-December 2020, 2,145 frauds worth $1.13M. Policies were tuned and frozen on validation, then applied to test once.

| Metric (test set) | Rule-based baseline (fixed cutoff) | **XGBoost + expected-cost policy** |
|---|---|---|
| Total cost: fraud loss + customer friction | $154.8k | **$9.8k** |
| Fraud cost avoided vs. approving everything | 86.3% | **99.1%** |
| Fraud dollars stopped | 91.7% | **99.5%** |
| Frauds caught (declined or stepped up) | 68.3% | **97.2%** |
| Precision of declines | 37.8% | **97.7%** |
| PR-AUC | 0.514 | **0.984** |
| Cards with a genuine purchase declined, per month | 25.2% | **0.69%** |
| Alerts per 1,000 transactions | 7.0 declines | **3.5 declines + 2.5 step-ups** |

**94% lower total cost than the rules ($145k less over six months), with 36x fewer genuine customers declined.** Costs use stated assumptions (a false decline costs $25, a step-up $2, a step-up stops 90% of fraud), and the recommendation holds across a wide range of them (§6.3).

---

## 2. Business Problem

Card issuers process millions of transactions, and only a tiny fraction are fraudulent. Two failures cost them money:

- **Missed fraud.** Fixed rules don't adapt as fraud patterns change, so losses slip through.
- **False alarms.** Strict thresholds decline genuine customers. Each one is a support call, a frustrated customer, and sometimes a lost account.

Accuracy can't measure this. With fraud under 1% of transactions, a model that approves everything scores over 99% accuracy and catches no fraud at all. The real question is where to draw the line so that **fraud losses plus friction costs** are as low as possible.

---

## 3. Solution Overview

CredGuard answers five business questions in order:

| # | Question | Output |
|---|---|---|
| 1 | Where does fraud happen? | Risk patterns by time, category, amount, customer age and region; fraud bursts per card |
| 2 | How much money is at stake? | Fraud exposure in dollars, by segment and per compromised card |
| 3 | Which model separates fraud best when fraud is rare? | Comparison of rules, Logistic Regression, Random Forest and XGBoost |
| 4 | What should happen to each transaction? | A cost-based approve / step-up / decline policy, tuned on validation and frozen |
| 5 | Why was a transaction flagged? | SHAP explanations and three plain-language reason codes per alert |

**Dataset:** [Sparkov credit card transactions](https://www.kaggle.com/datasets/kartik2112/fraud-detection). About 1.85M synthetic transactions from January 2019 to December 2020, covering 999 cardholders and 693 merchants. It includes cardholder, merchant, category, amount, timestamp and location for every transaction.

---

## 4. Architecture

### 4.1 High-level view

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
flowchart TB
    SRC["<b>Data Source</b><br/>Sparkov transactions (CSV)"]
    DE["<b>Storage and Data Engineering</b><br/>PostgreSQL in Docker<br/>SQL · SQLAlchemy · pandas"]
    ML["<b>Modelling</b><br/>scikit-learn · XGBoost<br/>Optuna · imbalanced-learn"]
    TRK["<b>Experiment Tracking</b><br/>MLflow"]
    DEC["<b>Decisioning and Explainability</b><br/>Calibrated costs · SHAP reason codes"]
    REP["<b>Analysis and Reporting</b><br/>Jupyter · Matplotlib<br/>Seaborn · Plotly"]

    SRC --> DE
    DE --> ML
    ML -.->|logs runs| TRK
    ML --> DEC
    DEC -.->|frozen policy| TRK
    DEC -->|risk scores| DE
    DEC --> REP
```

Each block is broken down below.

### 4.2 Storage and data engineering

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
flowchart TB
    CSV["Sparkov CSVs<br/>infra/data/"]

    subgraph PG["PostgreSQL 17 (Docker container)"]
        direction TB
        RAW["<b>raw</b> schema<br/>rows exactly as loaded"]
        STG["<b>staging</b> schema<br/>typed, cleaned, deduplicated"]
        CUS["core.customers"]
        MER["core.merchants"]
        TXN["core.transactions"]
        RAW --> STG
        STG --> CUS
        STG --> MER
        STG --> TXN
    end

    CSV -->|"ingest.py (COPY)"| RAW
```

### 4.3 Feature engineering

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
flowchart TB
    TXN["core.transactions"]
    WIN["SQL window functions<br/>per card, earlier transactions only<br/>labels used only once 30 days old"]

    subgraph FEAT["Behaviour features"]
        direction TB
        F1["<b>Velocity</b><br/>transactions in last 1h / 24h, vs. the card's usual rate"]
        F2["<b>Amount deviation</b><br/>vs. the card's own history"]
        F3["<b>Burst</b><br/>earlier $250+ purchases in last 24h"]
        F4["<b>Recency and novelty</b><br/>time since previous txn, usual category / hour"]
        F5["<b>Out-of-time risk</b><br/>category and merchant fraud rates"]
        F1 ~~~ F2 ~~~ F3 ~~~ F4 ~~~ F5
    end

    FT["features.transaction_features"]
    SPLIT["<b>Date-based split</b><br/>train: Jan 2019 to Mar 2020<br/>validation: Mar to Jun 2020<br/>test: Jun to Dec 2020"]

    TXN --> WIN --> FEAT --> FT --> SPLIT
```

### 4.4 Modelling and experiment tracking

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
flowchart TB
    TR["Training set<br/>features + fraud label"]
    IMB["<b>Imbalance handling</b><br/>class weights (SMOTE tested, rejected)"]

    subgraph MODELS["Candidate models"]
        direction TB
        M0["<b>Rules baseline</b><br/>hand-written points"]
        M1["<b>Logistic Regression</b>"]
        M2["<b>Random Forest</b>"]
        M3["<b>XGBoost</b><br/>tuned with Optuna"]
        M0 ~~~ M1 ~~~ M2 ~~~ M3
    end

    EV["<b>Validation period</b><br/>every choice: PR-AUC, dollar cost"]
    MLF["<b>MLflow</b><br/>parameters · metrics · models"]

    TR --> IMB --> MODELS
    MODELS --> EV
    MODELS -.->|every run logged| MLF
```

### 4.5 Decisioning and explainability

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
flowchart TB
    P["<b>XGBoost score</b><br/>per transaction"]
    CAL["<b>Isotonic calibration</b><br/>score → fraud probability p"]
    COST["<b>Expected cost per action</b><br/>approve: p·A · step-up: (1−p)·f + p·A·(1−s)<br/>decline: (1−p)·F"]

    subgraph TIERS["Decision tiers: cheapest action wins"]
        direction TB
        A1["<b>Approve</b>"]
        A2["<b>Step-up verification</b><br/>OTP / app push"]
        A3["<b>Decline</b>"]
        A1 ~~~ A2 ~~~ A3
    end

    FRZ["<b>Frozen in MLflow</b><br/>model · calibration · costs"]
    SHAP["<b>SHAP</b><br/>global drivers and<br/>three reason codes per alert"]

    P --> CAL --> COST --> TIERS
    COST -.-> FRZ
    P --> SHAP
```

### 4.6 Scoring and reporting

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
flowchart TB
    SEL["Frozen model + policy<br/>(latest MLflow decision run)"]
    SC["<b>score.py</b><br/>batch scoring + reason codes"]
    RS["<b>core.risk_scores</b><br/>score · p · action · reasons"]
    NB["<b>Jupyter notebooks</b><br/>EDA · results · SHAP"]
    FIG["<b>analysis/figures/</b><br/>charts used in this README"]

    SEL --> SC --> RS
    SEL --> NB --> FIG
```

---

## 5. Pipeline

| Phase | Step | Output | Code | Notebook |
|---|---|---|---|---|
| 0 | Environment | PostgreSQL running in Docker | `infra/` | — |
| 1 | Ingest | `raw` → `staging` → `core` schemas | `pipeline/sql/`, `ingest.py` | — |
| 2 | EDA and risk patterns | Fraud rates by hour, category, amount, age, region; segment profiles; fraud bursts per card | `eda.py` | `01_eda` |
| 3 | Financial exposure | Fraud dollars by segment, count vs. dollar ranking, loss avoided by stopping bursts early | `eda.py` | `02_exposure` |
| 4 | Feature engineering | `features.transaction_features` | `pipeline/sql/`, `features.py` | `03_features` |
| 5 | Baselines | Rules, Logistic Regression, Random Forest | `train.py`, `evaluate.py` | `04_baselines` |
| 6 | Advanced model | Tuned XGBoost (class weights) | `train.py` | `05_xgboost` |
| 7 | Decision analysis | Calibration, three cost-based policies, frozen policy, single test run, sensitivity, SMOTE vs. class weights | `decide.py` | `06_decision` |
| 8 | Explainability | SHAP global and local explanations, reason codes | `explain.py` | `07_explainability` |
| 9 | Scoring | `core.risk_scores` in PostgreSQL | `score.py` | — |

**How code and notebooks work together.** All logic lives in `pipeline/` as `.py` and `.sql` files, so it is tested and reused by the scoring script (and later by the Spark version). Notebooks in `analysis/` import that code, run it, and explain the output:

```python
from credguard import decide as D, explain as E, features as F
from credguard.db import get_engine

model, policy, run_id = D.load_frozen()              # frozen XGBoost + policy from MLflow
valid = F.load(get_engine(), ("valid",))             # feature rows for the validation period
X = valid[policy["features"]]

score = model.predict_proba(X)[:, 1]
action = D.actions(policy, "xgb", policy["recommended"], score, valid.amt)  # approve / step-up / decline
print(D.decision_metrics(valid, action))             # cost, recall, friction

reasons = E.reason_codes(X, E.shap_values(model, X)) # three plain-language reasons per row
```

---

## 6. Results

All numbers are on the **test set** (June-December 2020) unless marked validation. Each model uses its own policy, tuned on validation and frozen before test was scored.

### 6.1 Model comparison

Each model with its cheapest policy type (the expected-cost rule, for every model):

| Model | PR-AUC (validation / test) | Test cost | Frauds caught | Fraud $ stopped | Declines per 1,000 | Cards declined per month |
|---|---|---|---|---|---|---|
| Rules baseline | 0.557 / 0.514 | $76.2k | 74.5% | 96.9% | 3.4 | 9.4% |
| Logistic Regression | 0.787 / 0.761 | $66.8k | 86.9% | 96.3% | 3.1 | 5.1% |
| Random Forest | 0.966 / 0.944 | $21.2k | 94.1% | 99.2% | 3.6 | 3.7% |
| **XGBoost (Optuna)** | **0.990 / 0.984** | **$9.8k** | **97.2%** | **99.5%** | 3.5 | **0.69%** |

Approving everything would cost $1.133M. Even the rules gain a lot from the cost-based policy ($154.8k with a fixed cutoff → $76.2k), but the model's ranking quality still separates the results: XGBoost costs an eighth of the rules.

### 6.2 Policy comparison (XGBoost)

| Policy | Validation cost | Test cost | Cost per 1,000 txns (validation → test) |
|---|---|---|---|
| Single threshold (approve / decline) | $6.8k | $19.7k | $30.00 → $35.48 |
| Two cutoffs (approve / step-up / decline) | $4.0k | $16.3k | $17.52 → $29.38 |
| **Expected-cost rule** (recommended) | **$3.8k** | **$9.8k** | **$16.96 → $17.58** |

The expected-cost rule is not only the cheapest; it is the one that **holds up on new data**. Fixed score cutoffs degrade because the test score distribution shifted (the test fraud rate is 0.39% vs. 0.56% in validation). The rule weighs each transaction's amount against a calibrated probability, so it adapts.

### 6.3 Robustness

- **Cost assumptions:** varying one at a time (false decline F $5-100, step-up f $0.50-10, step-up stop rate s 50-99%), the expected-cost rule stays the cheapest policy or within 4% of it, without re-tuning.
- **SMOTE vs. class weights:** SMOTE (oversampling fraud on training rows only) lowered PR-AUC for Random Forest (0.966 → 0.958) and XGBoost (0.990 → 0.988) and raised every model's best-policy cost. Class weights are kept.
- **Optimism check:** the same policies tuned on test labels would cost less: the frozen two-cutoff policy costs 66% more than its test-tuned version, the expected-cost rule 30% more. Test-tuned numbers are only an upper bound (they use the answers); the results above are the honest single run.

### 6.4 What the model learned (SHAP)

- **Amount, category, the burst count** (other $250+ purchases on the card in the last 24 h) and **night-time** move predictions most. On frauds alone, the burst count has the largest effect.
- **Category works together with amount:** in shopping categories, where large purchases are normal, the category lowers the score even for frauds; in `gas_transport` and `grocery_pos` it is the category that flags them.
- **Reason codes carry information:** alerts whose top reason is the burst count are 93% fraud; alerts led by amount alone, 46%. 90% of false declines are amount-led, so an amount-only alert is the one worth a second look.
- **Hard cases:** the first large purchase of a burst (no history yet), and genuine heavy spenders with several large purchases in one day.

### 6.5 Charts

<details>
<summary>Where fraud happens: hour of day and amount</summary>

![Fraud rate and fraud dollars by hour](analysis/figures/01_hour.png)
![Fraud rate and fraud dollars by amount band](analysis/figures/01_amount_band.png)

Night hours (22:00-03:59) and $250+ transactions hold most fraud dollars. *Training period, `01_eda`.*

</details>

<details>
<summary>Fraud arrives in bursts: stopping the card early</summary>

![Fraud dollars per compromised card and loss avoided by blocking after the k-th fraud](analysis/figures/02_block_after_kth_fraud.png)
![Fraud rate by number of earlier $250+ purchases in 24h](analysis/figures/03_burst_feature.png)

Blocking a card after its first fraud would avoid 92% of fraud dollars; the burst count feature turns that into a signal. *`02_exposure`, `03_features`.*

</details>

<details>
<summary>Precision-recall curves (validation)</summary>

![Precision-recall curves for rules, Random Forest and XGBoost](analysis/figures/05_pr_curves.png)

*`05_xgboost`.*

</details>

<details>
<summary>Total cost vs. threshold (validation)</summary>

![Validation cost of a single threshold per model](analysis/figures/06_threshold_cost.png)

The cost curve has a sharp minimum just above the fraud rate: fewer alerts miss fraud, more alerts decline genuine customers. *`06_decision`.*

</details>

<details>
<summary>The expected-cost decision map</summary>

![Approve / step-up / decline regions by amount and calibrated probability](analysis/figures/06_decision_map.png)

Larger amounts are stepped up or declined at lower fraud probabilities. *`06_decision`.*

</details>

<details>
<summary>Test cost by model and policy</summary>

![Test cost by model and policy](analysis/figures/06_test_cost.png)

*`06_decision`, the single test run.*

</details>

<details>
<summary>Sensitivity to the cost assumptions (validation)</summary>

![XGBoost validation cost under other values of F, f and s](analysis/figures/06_sensitivity.png)

*`06_decision`.*

</details>

<details>
<summary>SHAP: global drivers and a false decline explained</summary>

![SHAP beeswarm on validation](analysis/figures/07_shap_beeswarm.png)
![SHAP waterfall of the highest-probability false decline](analysis/figures/07_false_decline.png)

The false decline: a genuine $3,404 purchase with five other $250+ purchases that day looks exactly like a fraud burst. *`07_explainability`.*

</details>

---

## 7. Recommended Decision Strategy

**XGBoost + calibrated probability + expected-cost rule.** For each transaction of amount A with calibrated fraud probability p, take the cheapest action in expectation:

| Action | Expected cost |
|---|---|
| Approve | p · A |
| Step-up verification (OTP / app push) | (1 − p) · f + p · A · (1 − s) |
| Decline | (1 − p) · F |

**What that means in practice**, with the default costs:

| Amount | Step-up from | Decline from |
|---|---|---|
| $10 | p ≥ 18% | p ≥ 96% |
| $100 | p ≥ 2.2% | p ≥ 70% |
| $1,000 | p ≥ 0.22% | p ≥ 19% |

**On the test set:**

| Tier | Share of transactions | Fraud $ in tier | Genuine transactions in tier |
|---|---|---|---|
| Approve | 99.39% | 0.3% ($3.0k) | 552,283 |
| Step-up verification | 0.25% | 2.8% ($32.0k; 90% assumed stopped) | 1,246 |
| Decline | 0.35% | 96.9% ($1.10M) | 45 |

**Cost assumptions** (the data has no friction costs or step-up outcomes, so these are assumptions; see §6.3 for sensitivity):

| Outcome | Cost used |
|---|---|
| Fraud approved | The transaction amount A |
| Fraud stepped up | 10% of A (s = 90% of step-ups stop the fraudster) |
| Genuine customer declined | F = $25 (support call, lost interchange, churn risk) |
| Genuine customer stepped up | f = $2 (message cost, small annoyance) |

Each alert in `core.risk_scores` carries three reason codes, for example: *"4 other $250+ purchases on the card in the last 24 h"*, *"amount 11.1x the card's typical purchase"*, *"night-time purchase (22:00-04:00)"*.

---

## 8. Tech Stack and Roadmap

| Layer | v1: MVP (complete) | v2: Enterprise (planned) |
|---|---|---|
| Storage | PostgreSQL in Docker | Delta Lake on Databricks |
| Data engineering | SQL + pandas | PySpark / Spark SQL |
| Python ↔ database | SQLAlchemy + psycopg | Spark connectors / Unity Catalog |
| Models | scikit-learn, XGBoost | Same, trained on Spark data |
| Class imbalance | Class weights (SMOTE via imbalanced-learn tested) | Same |
| Tuning | Optuna | Optuna with distributed trials |
| Tracking | MLflow (local SQLite store) | MLflow tracking server + model registry |
| Explainability | SHAP (XGBoost TreeSHAP) | SHAP |
| Visualisation | Matplotlib, Seaborn, Plotly | Dashboard |
| Scoring | Batch script → PostgreSQL | Real-time API (candidate: FastAPI) |
| Environment | Docker (database), Jupyter, Git | Fully containerised, CI/CD |

### Target enterprise architecture (v2)

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
flowchart TB
    IN["Transaction stream / files"]
    DL["<b>Delta Lake on Databricks</b><br/>bronze · silver · gold tables"]
    SP["<b>PySpark / Spark SQL</b><br/>feature pipelines"]
    REG["<b>MLflow Model Registry</b><br/>versioned models"]
    API["<b>Real-time scoring API</b><br/>candidate: FastAPI"]
    MON["<b>Monitoring</b><br/>data and model drift"]

    IN --> DL --> SP --> REG --> API --> MON
```

---

## 9. Design Decisions and Trade-offs

Full list with evidence: [`analysis/docs/decision_log.md`](analysis/docs/decision_log.md). Method details: [`analysis/docs/methodology.md`](analysis/docs/methodology.md).

<details>
<summary><b>Why PostgreSQL first, Spark later?</b></summary>

1.85M rows fit comfortably on one machine. PostgreSQL teaches schema design, SQL window functions and loading data without cluster overhead. The feature logic is written in SQL, so moving to Spark SQL in v2 is a translation, not a redesign.

</details>

<details>
<summary><b>Why PR-AUC and dollar cost instead of accuracy or ROC-AUC?</b></summary>

With fraud under 1% of transactions, accuracy rewards doing nothing, and ROC-AUC looks strong even when most alerts are false. PR-AUC focuses on how well the model finds the rare fraud cases and how many of its alerts are real. Dollar cost then decides what to do with each score.

</details>

<details>
<summary><b>Why a date-based split, with a separate validation period?</b></summary>

A deployed model always scores future transactions. Training on earlier months and testing on later ones mirrors that; a random split leaks future behaviour into training. Every choice (features, hyperparameters, thresholds, calibration, SMOTE or not) was made on the validation period, and the test period was scored once, after the policy was frozen in MLflow.

</details>

<details>
<summary><b>Why an expected-cost rule instead of fixed thresholds?</b></summary>

A missed $2,000 fraud and a missed $5 fraud are not the same error, and neither is the same as a declined genuine customer. The expected-cost rule prices each action for each transaction from its amount and its calibrated fraud probability, so a $1,000 purchase is stepped up at a much lower probability than a $10 one. It was the cheapest policy on validation and, unlike fixed cutoffs, kept its cost per transaction on the test period.

</details>

<details>
<summary><b>Why calibrate the model?</b></summary>

XGBoost trained with class weights ranks well but its scores are not probabilities (scores of 0.2-0.5 were only 5.5% fraud). The expected-cost rule multiplies p by dollar amounts, so p must be a real probability. An isotonic map fitted on validation fixes that.

</details>

<details>
<summary><b>Why logic in .py files and notebooks for presentation?</b></summary>

Code in files can be tested, reused by the scoring script and ported to Spark. Notebooks show the outputs and explain them. If logic lived only in notebooks, it would get copied around and could break when cells run out of order.

</details>

<details>
<summary><b>Why class weights and not SMOTE?</b></summary>

Class weights handle imbalance without inventing data. SMOTE was tested after every model had been trained with class weights: each model was retrained with SMOTENC (training rows only) and compared on PR-AUC and on total cost at its own tuned policy. SMOTE lowered PR-AUC for Random Forest and XGBoost and raised every model's cost, so class weights stay.

</details>

<details>
<summary><b>Why Sparkov over other fraud datasets?</b></summary>

The popular ULB dataset has anonymised features (V1 to V28), which leaves nothing to engineer and little for SQL to do. Sparkov has real fields such as cardholder, merchant, category, amount, time and location. Those support behavioural features, a relational schema and dollar-based cost analysis.

</details>

---

## 10. Quickstart

**Prerequisites:** Docker Desktop, Python 3.12, and a [Kaggle API token](https://www.kaggle.com/docs/api). An NVIDIA GPU is optional (XGBoost fits about 8x faster).

### 10.1 Set up

```bash
# 1. Clone the repository
git clone https://github.com/Etrlnx/CredGuard.git
cd CredGuard

# 2. Configure database credentials (then edit the password)
cp infra/.env.example infra/.env

# 3. Start PostgreSQL
docker compose -f infra/docker-compose.yml up -d

# 4. Create a virtual environment and install dependencies
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e pipeline          # the credguard package
```

### 10.2 Rebuild the data and models

The trained models, the Optuna study and the frozen policy live in a local MLflow store (`mlruns/`), which is **not** in the repository. Rebuild it with the steps below, in order; each step reads what the previous one wrote.

```bash
# 5. Download the Sparkov dataset (about 480 MB)
kaggle datasets download -d kartik2112/fraud-detection -p infra/data --unzip

# 6. Load raw → staging → core (about 4 min)
python -m credguard.ingest

# 7. Build features.transaction_features (about 3 min)
python -m credguard.features

# 8. Train the rules, Logistic Regression and Random Forest baselines (logged to MLflow)
python -m credguard.train baselines

# 9. Tune XGBoost with Optuna, 50 trials (about 7 min on a GPU, several times longer on CPU)
export XGB_DEVICE=cuda           # optional, GPU only. PowerShell: $env:XGB_DEVICE="cuda"
python -m credguard.train xgb

# 10. Tune the decision policies on validation, freeze them in MLflow, score test once
python -m credguard.decide

# 11. Batch-score the test period into core.risk_scores (score, p, action, reason codes)
python -m credguard.score        # other periods: --datasets valid test

# 12. Run the tests
pytest pipeline/tests
```

Then open the notebooks in `analysis/notebooks/` (they read the database and the MLflow store), or browse the runs:

```bash
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
```

**Expect small differences from the numbers in this README.** Seeds are fixed, but CPU and GPU runs (`XGB_DEVICE`) build slightly different trees, and parallel tree sums differ between machines. The published results were produced on a GPU. The conclusions (model ranking, recommended policy) do not change; individual dollar figures can move by a small percentage.

---

## 11. Repository Structure

The project is split into three areas: **infrastructure**, **pipeline logic** and **analysis**.

```
CredGuard/
├── infra/                    # Environment and storage
│   ├── docker-compose.yml    #   PostgreSQL 17 container
│   ├── .env.example          #   Credential template (copy to .env)
│   ├── data/                 #   Raw Sparkov CSVs (git-ignored)
│   └── db/                   #   PostgreSQL data files (git-ignored)
│
├── pipeline/                 # Data engineering and ML logic
│   ├── sql/                  #   Schemas, staging, core, features, risk_scores
│   ├── src/credguard/        #   db, ingest, eda, features, train, evaluate, decide, explain, score
│   └── tests/                #   Automated tests for pipeline code
│
├── analysis/                 # Interpretation and presentation
│   ├── notebooks/            #   01_eda to 07_explainability
│   ├── figures/              #   Charts used in this README
│   └── docs/                 #   Methodology, data dictionary, decision log
│
├── README.md
├── index.json                # Registry of every code file and its functions
├── requirements.txt
└── .gitignore
```

`mlruns/` (MLflow store, Optuna study) is created locally by the rebuild steps and is git-ignored.

---

## 12. Limitations

- **Synthetic data.** Sparkov is simulated, and its fraud is cleaner than real card fraud: every compromised card has exactly one burst of large night-time purchases. That is why PR-AUC reaches 0.98. The method transfers to real data; the exact numbers will not.
- **Assumed costs.** The data has no friction costs or step-up outcomes, so the false-decline cost ($25), step-up cost ($2) and step-up stop rate (90%) are assumptions. The sensitivity analysis shows the recommendation holds across a wide range, but an issuer would plug in its own values.
- **No real label delay.** Labels in the data are known immediately. The features simulate a 30-day chargeback delay, but the models were trained as if every label were already known; in production, the newest fraud would be missing from training.
- **Replay, not a live test.** Results replay recorded transactions. They can't show how fraudsters adapt once declined, or how customers react to step-ups.
- **Friction measured on 999 cards.** Each Sparkov card makes about 70 purchases a month, far more than a real cardholder, so "% of cards declined per month" is useful for comparing policies, not as a real-world level.
- **Batch scoring only in v1.** Real-time latency and streaming are out of scope until v2.
- **Single-node database.** PostgreSQL is enough for this dataset. Much larger volumes are the reason for the v2 Spark migration.

---

## 13. Version History

| Version | Stack | Status |
|---|---|---|
| v1: MVP | PostgreSQL + pandas + scikit-learn / XGBoost + MLflow + SHAP | Complete |
| v2: Enterprise | PySpark + Delta Lake + Databricks + MLflow registry + real-time API | Planned |
