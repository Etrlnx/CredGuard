# CredGuard: Credit Card Fraud Risk Intelligence

> An end-to-end fraud detection pipeline that chooses alert thresholds by **financial cost**, not accuracy, balancing money lost to fraud against friction for genuine customers.

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-17-4169E1?logo=postgresql&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Model-EB5B2C)
![MLflow](https://img.shields.io/badge/MLflow-Tracking-0194E2?logo=mlflow&logoColor=white)
![Status](https://img.shields.io/badge/Status-MVP%20in%20development-orange)

**Status:** v1 (MVP) is in development. The results tables fill in as each phase is completed. No number appears here until it has been measured on the held-out test set.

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

| Metric (held-out test set) | Rule-based baseline | Best model at cost-optimal threshold |
|---|---|---|
| Share of fraud dollars caught | — | — |
| Precision | — | — |
| Recall | — | — |
| PR-AUC | — | — |
| Genuine customers flagged (false-alarm rate) | — | — |
| Net loss avoided vs. baseline | — | — |

*Filled in after Phase 7 (decision analysis).*

---

## 2. Business Problem

Card issuers process millions of transactions, and only a tiny fraction are fraudulent. Two failures cost them money:

- **Missed fraud.** Fixed rules don't adapt as fraud patterns change, so losses slip through.
- **False alarms.** Strict thresholds decline genuine customers. Each one is a support call, a frustrated customer, and sometimes a lost account.

Accuracy can't measure this. With fraud under 1% of transactions, a model that approves everything scores over 99% accuracy and catches no fraud at all. The real question is where to draw the line so that **fraud losses plus friction costs** are as low as possible.

---

## 3. Solution Overview

CredGuard answers four business questions in order:

| # | Question | Output |
|---|---|---|
| 1 | Where does fraud happen? | Risk patterns by time, category, amount, customer age and region |
| 2 | How much money is at stake? | Fraud exposure in dollars, by segment |
| 3 | Which model separates fraud best when fraud is rare? | Comparison of rules, Logistic Regression, Random Forest and XGBoost |
| 4 | Where should the alert line be drawn? | Cost-optimal thresholds and an approve / step-up / decline policy |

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
    DEC["<b>Decisioning and Explainability</b><br/>Cost-based thresholds · SHAP"]
    REP["<b>Analysis and Reporting</b><br/>Jupyter · Matplotlib<br/>Seaborn · Plotly"]

    SRC --> DE
    DE --> ML
    ML -.->|logs runs| TRK
    ML --> DEC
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

    CSV -->|"ingest.py (SQLAlchemy)"| RAW
```

### 4.3 Feature engineering

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
flowchart TB
    TXN["core.transactions"]
    WIN["SQL window functions<br/>partitioned by card, ordered by time"]

    subgraph FEAT["Behaviour features"]
        direction TB
        F1["<b>Velocity</b><br/>transactions in last 1h / 24h"]
        F2["<b>Amount deviation</b><br/>vs. the card's rolling average"]
        F3["<b>Recency</b><br/>time since previous transaction"]
        F4["<b>Geography</b><br/>distance from cardholder's home"]
        F5["<b>Category risk</b><br/>historical fraud rate of category"]
        F1 ~~~ F2 ~~~ F3 ~~~ F4 ~~~ F5
    end

    FT["features.transaction_features"]
    SPLIT["<b>Date-based split</b><br/>train: 1 Jan 2019 to 21 Jun 2020<br/>test: 21 Jun 2020 to 31 Dec 2020"]

    TXN --> WIN --> FEAT --> FT --> SPLIT
```

### 4.4 Modelling and experiment tracking

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
flowchart TB
    TR["Training set<br/>features + fraud label"]
    IMB["<b>Imbalance handling</b><br/>class weights, SMOTE as an experiment"]

    subgraph MODELS["Candidate models"]
        direction TB
        M0["<b>Rules baseline</b><br/>hand-written thresholds"]
        M1["<b>Logistic Regression</b>"]
        M2["<b>Random Forest</b>"]
        M3["<b>XGBoost</b><br/>tuned with Optuna"]
        M0 ~~~ M1 ~~~ M2 ~~~ M3
    end

    EV["<b>Evaluation on test set</b><br/>Precision · Recall · PR-AUC"]
    MLF["<b>MLflow</b><br/>parameters · metrics · models"]

    TR --> IMB --> MODELS
    MODELS --> EV
    MODELS -.->|every run logged| MLF
```

### 4.5 Decisioning and explainability

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
flowchart TB
    P["<b>Fraud probability</b><br/>per transaction, from best model"]
    COST["<b>Cost function</b><br/>missed fraud = transaction amount<br/>false alarm = fixed friction cost"]
    SWEEP["<b>Threshold sweep</b><br/>pick thresholds with lowest total cost"]

    subgraph TIERS["Decision tiers"]
        direction TB
        A1["<b>Approve</b><br/>low risk"]
        A2["<b>Step-up verification</b><br/>medium risk (OTP / call)"]
        A3["<b>Decline</b><br/>high risk"]
        A1 ~~~ A2 ~~~ A3
    end

    SHAP["<b>SHAP</b><br/>global drivers and<br/>per-transaction reasons"]

    P --> COST --> SWEEP --> TIERS
    P --> SHAP
```

### 4.6 Scoring and reporting

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
flowchart TB
    SEL["Selected model + thresholds"]
    SC["<b>score.py</b><br/>batch scoring"]
    RS["<b>core.risk_scores</b><br/>PostgreSQL"]
    NB["<b>Jupyter notebooks</b><br/>EDA · results · SHAP"]
    FIG["<b>analysis/figures/</b><br/>charts used in this README"]

    SEL --> SC --> RS --> NB --> FIG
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
| 7 | Decision analysis | Cost-optimal thresholds, decision tiers, SMOTE vs. class weights | `evaluate.py` | `06_decision` |
| 8 | Explainability | SHAP global and local explanations | `explain.py` | `07_explainability` |
| 9 | Scoring | `core.risk_scores` in PostgreSQL | `score.py` | — |

**How code and notebooks work together.** All logic lives in `pipeline/` as `.py` and `.sql` files, so it is reproducible and can be reused by the scoring script and the later Spark version. Notebooks in `analysis/` import that code, run it, and explain the output:

```python
from credguard.db import get_engine
from credguard.features import load_features
from credguard.train import train_xgb
from credguard.evaluate import pr_curve, cost_curve

engine = get_engine()
X_train, y_train, X_test, y_test = load_features(engine)
model = train_xgb(X_train, y_train)

pr_curve(model, X_test, y_test)
cost_curve(model, X_test, y_test)
```

---

## 6. Results

### 6.1 Model comparison

| Model | Precision | Recall | PR-AUC | Fraud $ caught |
|---|---|---|---|---|
| Rules baseline | — | — | — | — |
| Logistic Regression | — | — | — | — |
| Random Forest | — | — | — | — |
| XGBoost (Optuna) | — | — | — | — |

### 6.2 Charts

<details>
<summary>Precision-recall curves</summary>

*Added after Phase 6.*

</details>

<details>
<summary>Total cost vs. threshold</summary>

*Added after Phase 7.*

</details>

<details>
<summary>SHAP feature importance</summary>

*Added after Phase 8.*

</details>

---

## 7. Recommended Decision Strategy

| Tier | Score range | Action | Share of transactions | Fraud $ in tier |
|---|---|---|---|---|
| Approve | — | Let the transaction through | — | — |
| Step-up verification | — | Ask for OTP or a confirmation call | — | — |
| Decline | — | Block and alert the cardholder | — | — |

**Cost assumptions**

| Outcome | Cost used |
|---|---|
| Missed fraud | The transaction amount |
| False alarm | A fixed friction cost per genuine customer flagged (value to be set, with a sensitivity analysis across a range) |

---

## 8. Tech Stack and Roadmap

| Layer | v1: MVP (current) | v2: Enterprise (planned) |
|---|---|---|
| Storage | PostgreSQL in Docker | Delta Lake on Databricks |
| Data engineering | SQL + pandas | PySpark / Spark SQL |
| Python ↔ database | SQLAlchemy + psycopg | Spark connectors / Unity Catalog |
| Models | scikit-learn, XGBoost | Same, trained on Spark data |
| Class imbalance | Class weights, imbalanced-learn | Same |
| Tuning | Optuna | Optuna with distributed trials |
| Tracking | MLflow (local files) | MLflow tracking server + model registry |
| Explainability | SHAP | SHAP |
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

<details>
<summary><b>Why PostgreSQL first, Spark later?</b></summary>

1.85M rows fit comfortably on one machine. PostgreSQL teaches schema design, SQL window functions and loading data without cluster overhead. The feature logic is written in SQL, so moving to Spark SQL in v2 is a translation, not a redesign.

</details>

<details>
<summary><b>Why PR-AUC instead of accuracy or ROC-AUC?</b></summary>

With fraud under 1% of transactions, accuracy rewards doing nothing, and ROC-AUC looks strong even when most alerts are false. PR-AUC focuses on how well the model finds the rare fraud cases and how many of its alerts are real.

</details>

<details>
<summary><b>Why a date-based split instead of a random split?</b></summary>

A deployed model always scores future transactions. Training on earlier months and testing on later ones mirrors that. A random split leaks future behaviour into training and makes results look better than they will be in production.

</details>

<details>
<summary><b>Why choose thresholds by cost?</b></summary>

A missed $2,000 fraud and a missed $5 fraud are not the same error, and neither is the same as a declined genuine customer. Putting a dollar cost on each outcome turns threshold choice into a business decision that can be defended.

</details>

<details>
<summary><b>Why logic in .py files and notebooks for presentation?</b></summary>

Code in files can be tested, reused by the scoring script and ported to Spark. Notebooks show the outputs and explain them. If logic lived only in notebooks, it would get copied around and could break when cells run out of order.

</details>

<details>
<summary><b>Why class weights before SMOTE?</b></summary>

Class weights handle imbalance without inventing data. SMOTE, which creates synthetic fraud examples, is tested only after every model has been trained with class weights. Each model is then retrained with SMOTE (applied to the training data only) and the two versions are compared on PR-AUC and on total cost at their own tuned thresholds. The choice is made on the validation period; the test set only reports the result.

</details>

<details>
<summary><b>Why Sparkov over other fraud datasets?</b></summary>

The popular ULB dataset has anonymised features (V1 to V28), which leaves nothing to engineer and little for SQL to do. Sparkov has real fields such as cardholder, merchant, category, amount, time and location. Those support behavioural features, a relational schema and dollar-based cost analysis.

</details>

---

## 10. Quickstart

**Prerequisites:** Docker Desktop, Python 3.11+, and a [Kaggle API token](https://www.kaggle.com/docs/api).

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

# 5. Download the Sparkov dataset
kaggle datasets download -d kartik2112/fraud-detection -p infra/data --unzip

# 6. Load raw → staging → core (about 1 minute), then check the load
python -m credguard.ingest
pytest pipeline/tests
```

The commands for training and scoring are added here as each phase is completed.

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
│   ├── sql/                  #   Schema DDL and feature-building SQL
│   ├── src/credguard/        #   db, ingest, eda, features, train, evaluate, explain, score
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

---

## 12. Limitations

- **Synthetic data.** Sparkov is simulated, so fraud patterns are cleaner than in real card data. The method transfers to real data, but the exact numbers will not.
- **Assumed friction cost.** The cost of a false alarm varies by bank. A sensitivity analysis shows how the recommended thresholds shift across a range of values.
- **Batch scoring only in v1.** Real-time latency and streaming are out of scope until v2.
- **Single-node database.** PostgreSQL is enough for this dataset. Much larger volumes are the reason for the v2 Spark migration.

---

## 13. Version History

| Version | Stack | Status |
|---|---|---|
| v1: MVP | PostgreSQL + pandas + scikit-learn / XGBoost | In development |
| v2: Enterprise | PySpark + Delta Lake + Databricks + MLflow registry | Planned |
