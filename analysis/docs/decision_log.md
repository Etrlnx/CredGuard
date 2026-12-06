# Decision Log

Choices made while building the v1 MVP, with the reason and the evidence. Every modelling choice was made on the validation period; the test set was used once, at the end.

| Date | Decision | Why | Evidence |
|---|---|---|---|
| 2026-12-01 | Sparkov over ULB, IEEE-CIS and PaySim | Real fields (card, merchant, category, amount, time, location) allow behavioural features, a relational schema and dollar costs. ULB is anonymised (V1-V28), IEEE-CIS is heavy for an MVP, PaySim is mobile money | — |
| 2026-12-01 | PostgreSQL in Docker first, Spark in v2 | 1.85M rows fit on one machine; feature logic in SQL ports to Spark SQL | Ingest about 4 min, feature build about 3 min |
| 2026-12-01 | Category stored on transactions, not merchants | 7 merchants trade under more than one category | Profiling in Phase 1 |
| 2026-12-02 | Date-based split; validation = last 3 months of fraudTrain; test = fraudTest, used once | A deployed model scores the future; a random split leaks future behaviour | — |
| 2026-12-02 | Card features use only earlier transactions; labels only once 30 days old | No look-ahead; chargebacks arrive late in reality | `04_features.sql` |
| 2026-12-02 | Gender excluded from features | Weak signal and a fairness risk | EDA: small differences by gender |
| 2026-12-02 | `card_txn_index` not a feature | Every card starts on 2019-01-01, so it acts as a clock and would not transfer to test | Mean 751 train, 1,659 valid, 2,209 test |
| 2026-12-02 | Decide by dollar cost, with approve / step-up / decline tiers | Missed fraud costs its amount; a false decline costs friction; accuracy can't weigh these | — |
| 2026-12-02 | Freeze thresholds and calibration on validation, log them with the model | Re-tuning on scored data overstates results | Toy demo: test-tuned looked 2-25% cheaper on single test months |
| 2026-12-06 | Models compared at the rules' alert volume (7.7 per 1,000) plus PR-AUC until Phase 7 | Equal analyst workload makes precision and recall comparable | `04_baselines` |
| 2026-12-06 | `new_merchant` dropped from model features | Changes PR-AUC by ≤ 0.002 and drifts like a clock (42% train, 9% test) | LR 0.7896 vs. 0.7874; RF 0.9655 vs. 0.9658 |
| 2026-12-06 | XGBoost is the production model | Highest validation PR-AUC (0.990 vs. RF 0.966); every Optuna trial beat RF | `05_xgboost` |
| 2026-12-06 | Isotonic calibration over Platt | Lower held-out Brier on a time split inside validation | 0.00031 vs. 0.00032 (raw 0.00038) |
| 2026-12-06 | Costs F = $25, f = $2, s = 90% (assumptions) | The data has no friction costs or step-up outcomes | Sensitivity: the recommendation holds over F $5-100, f $0.50-10, s 50-99% |
| 2026-12-06 | Cutoffs placed halfway to the next lower score | A transaction sitting exactly on a cut flipped between GPU and CPU runs ($23-25 cost difference) | Changed no validation result |
| 2026-12-06 | Recommended policy: expected-cost rule | Cheapest XGBoost policy on validation; also the most stable from validation to test per 1,000 transactions | Validation $3.8k vs. $4.0k / $6.8k; test $9.8k vs. $16.3k / $19.7k |
| 2026-12-06 | Class weights, no SMOTE | SMOTE lowered PR-AUC for RF and XGBoost and raised every model's best-policy cost | XGB $3.8k → $4.0k; RF $8.1k → $9.2k; LR $32.9k → $34.4k |
| 2026-12-06 | SHAP computed by XGBoost (`pred_contribs`), `shap` library for plots only | Exact TreeSHAP with native categorical support, no version coupling between `shap` and XGBoost 3 | Rows add up to the model margin (tested) |
| 2026-12-06 | Three reason codes per alert | The top three features carry about 80% of the upward push on an alert | `07_explainability` |
| 2026-12-06 | Batch scoring into `core.risk_scores`; default scope is the test period | v1 is batch; scoring training rows would be in-sample | Re-scored test reproduces the frozen result ($9,771) |

## Open

- **Friction costs:** real values for F, f and s would come from the issuer.
- **Real-data check:** rerunning the modelling and decision layer on real (anonymised) data such as ULB is proposed, not decided.
- **v2:** Spark / Delta Lake, MLflow registry, real-time scoring API and drift monitoring.
