# Betting Risk Detection — ML System Architecture

## Senior ML Architect Design Document

---

## 1. System Overview

Four detection modules, each with dedicated models, unified by a shared feature store and a real-time scoring gateway.

```
┌─────────────────────────────────────────────────────────┐
│                   Event Stream (Kafka)                   │
│         bets · logins · deposits · market-odds           │
└──────────────┬──────────────────────────┬───────────────┘
               │                          │
       ┌───────▼────────┐       ┌─────────▼──────────┐
       │  Feature Store  │       │  Real-Time Feature  │
       │   (Offline)     │       │   Engine (Flink)    │
       │  Delta Lake /   │       │  sliding windows,   │
       │  Feast          │       │  session aggs       │
       └───────┬────────┘       └─────────┬──────────┘
               │                          │
       ┌───────▼──────────────────────────▼──────────┐
       │           Model Serving Layer                │
       │                                              │
       │  ┌────────────┐  ┌────────────┐             │
       │  │ XGBoost    │  │ LSTM       │             │
       │  │ (Tabular)  │  │ (Sequence) │             │
       │  └────────────┘  └────────────┘             │
       │  ┌────────────┐  ┌────────────┐             │
       │  │ Isolation  │  │ Ensemble   │             │
       │  │ Forest     │  │ Scorer     │             │
       │  └────────────┘  └────────────┘             │
       └──────────────────┬──────────────────────────┘
                          │
                ┌─────────▼──────────┐
                │  Risk Decision API  │
                │  (thresholds, rules │
                │   + ML scores)      │
                └─────────┬──────────┘
                          │
              ┌───────────▼────────────┐
              │  Actions: alert, limit, │
              │  cooldown, block        │
              └────────────────────────┘
```

---

## 2. Detection Targets

| # | Behaviour              | Why It Matters                              | Primary Model     |
|---|------------------------|---------------------------------------------|--------------------|
| 1 | Loss chasing           | Player increases stakes after losses         | XGBoost + LSTM     |
| 2 | Sudden stake increase  | Abnormal jump relative to player baseline    | Isolation Forest   |
| 3 | Arbitrage patterns     | Correlated bets exploiting odds gaps         | XGBoost classifier |
| 4 | Session addiction       | Extended/compulsive session behaviour        | LSTM autoencoder   |

---

## 3. Feature Engineering

### 3.1 Customer-Level Features (batch, updated daily)

| Feature                        | Type    | Description                                        |
|--------------------------------|---------|----------------------------------------------------|
| `account_age_days`             | int     | Days since registration                            |
| `lifetime_deposit_total`       | float   | Sum of all deposits                                |
| `lifetime_withdrawal_total`    | float   | Sum of all withdrawals                             |
| `deposit_to_withdrawal_ratio`  | float   | Deposits / max(withdrawals, 1)                     |
| `avg_monthly_bet_count`        | float   | Mean bets per calendar month                       |
| `avg_stake_amount`             | float   | Historical mean stake                              |
| `std_stake_amount`             | float   | Historical stake standard deviation                |
| `preferred_sport_entropy`      | float   | Shannon entropy over sport categories              |
| `self_exclusion_history`       | bool    | Ever self-excluded                                 |
| `kyc_risk_tier`                | cat     | KYC risk classification (low/med/high)             |
| `responsible_gambling_flags`   | int     | Count of prior RG interventions                    |

### 3.2 Market / Bet Features (per-event)

| Feature                        | Type    | Description                                        |
|--------------------------------|---------|----------------------------------------------------|
| `odds_decimal`                 | float   | Decimal odds at placement                          |
| `odds_movement_pct`            | float   | % change in odds since market open                 |
| `market_liquidity_rank`        | int     | Liquidity bucket (1-5)                             |
| `event_minutes_to_start`       | int     | Minutes until event starts                         |
| `is_live_bet`                  | bool    | In-play vs pre-match                               |
| `sport_id`                     | cat     | Sport category                                     |
| `league_tier`                  | cat     | Tier of competition (1=top, 4=obscure)             |
| `selection_implied_prob`       | float   | 1 / odds — implied probability                     |
| `overround`                    | float   | Market overround (bookmaker margin)                |

### 3.3 Behavioural / Session Features (real-time, Flink windows)

| Feature                              | Window   | Description                                              |
|--------------------------------------|----------|----------------------------------------------------------|
| `bets_last_5min`                     | 5 min    | Bet count in sliding window                              |
| `bets_last_30min`                    | 30 min   | Bet count in sliding window                              |
| `stake_sum_last_30min`               | 30 min   | Total staked in window                                   |
| `stake_zscore_vs_30d`               | 30 min   | (current_stake - mean_30d) / std_30d                     |
| `consecutive_losses`                 | session  | Running count of sequential losses                       |
| `stake_after_loss_ratio`             | session  | stake[i] / stake[i-1] when bet[i-1] was a loss          |
| `loss_chase_score`                   | session  | Weighted sum: consecutive_losses × stake_increase_pct    |
| `session_duration_min`               | session  | Minutes since first bet in session (30-min gap = new)    |
| `session_bet_count`                  | session  | Bets placed in current session                           |
| `time_between_bets_avg`             | session  | Mean seconds between consecutive bets                    |
| `time_between_bets_cv`              | session  | Coefficient of variation of inter-bet times              |
| `deposit_during_session`             | session  | Boolean — deposited mid-session                          |
| `unique_markets_session`             | session  | Distinct markets bet on in session                       |
| `hour_of_day`                        | instant  | 0-23, captures late-night patterns                       |
| `day_of_week`                        | instant  | 0-6                                                      |
| `correlated_bet_count_1h`            | 1 hour   | Bets on opposing outcomes of same event within 1h        |
| `cross_bookmaker_flag`               | 1 hour   | Detected via shared wallet / affiliate data              |
| `arb_profit_estimate`                | per-pair | Estimated guaranteed profit from opposing selections     |

---

## 4. Model Selection & Architecture

### 4.1 Model A — XGBoost (Loss Chasing + Arbitrage)

**Why XGBoost:** Tabular features, fast inference (<5ms p99), interpretable via SHAP, handles missing values natively.

```
Target (loss chasing):  binary — did the player enter a harmful chase pattern
                        labelled by RG analysts + rule-based heuristics

Target (arbitrage):     binary — was this bet part of an arb cluster
                        labelled by post-hoc margin analysis

Hyperparameter search space (Optuna):
  max_depth:        [3, 8]
  learning_rate:    [0.01, 0.3]   log-uniform
  n_estimators:     [200, 1500]
  subsample:        [0.6, 1.0]
  colsample_bytree: [0.5, 1.0]
  scale_pos_weight: auto (class imbalance)
  eval_metric:      aucpr          (precision-recall AUC — imbalanced data)
```

**Feature importance:** Use SHAP TreeExplainer for per-prediction explanations — required for regulatory audits.

### 4.2 Model B — LSTM Sequence Model (Session Addiction + Loss Chasing Temporal)

**Why LSTM:** Captures temporal dependencies in bet sequences that tabular models miss.

```
Input:  sequence of last N bets (N=50, zero-padded)
        each bet = vector of [stake_norm, odds, outcome, time_delta,
                              sport_encoded, is_live, session_flag]

Architecture:
  ┌─────────────────────────────────┐
  │ Input (batch, 50, 7)            │
  │ → Masking (zero-padded)         │
  │ → LSTM(128, return_sequences)   │
  │ → Dropout(0.3)                  │
  │ → LSTM(64)                      │
  │ → Dropout(0.3)                  │
  │ → Dense(32, ReLU)               │
  │ → Dense(4, sigmoid)             │  ← multi-label: [chase, spike,
  │                                 │     arb, addiction]
  └─────────────────────────────────┘

Training:
  - Loss: binary cross-entropy per head
  - Optimizer: AdamW, lr=1e-3, weight_decay=1e-4
  - Early stopping on validation AUCPR (patience=5)
```

**Autoencoder variant (unsupervised addiction detection):**

When labels are scarce, train an LSTM autoencoder on "normal" sessions. Reconstruction error becomes the anomaly score.

```
Encoder: LSTM(128) → LSTM(32)       ← latent space
Decoder: RepeatVector → LSTM(32) → LSTM(128) → TimeDistributed(Dense(7))

Anomaly threshold: 95th percentile of reconstruction error on validation set
```

### 4.3 Model C — Isolation Forest (Sudden Stake Increase)

**Why Isolation Forest:** Unsupervised, no labels needed, naturally detects outliers in stake behaviour.

```
Features:
  - stake_zscore_vs_30d
  - stake_sum_last_30min / avg_daily_stake
  - max_single_stake_session / lifetime_max_stake
  - deposit_during_session (binary)
  - session_duration_min

Parameters:
  n_estimators:    300
  contamination:   0.02    (expected 2% anomaly rate, tuned with analysts)
  max_samples:     'auto'
  random_state:    42
```

### 4.4 Ensemble Scorer

All models feed into a final risk score:

```python
def compute_risk_score(xgb_chase, xgb_arb, lstm_multi, iforest_score):
    """
    Weighted ensemble. Weights tuned via logistic regression
    on a holdout set with analyst-confirmed labels.
    """
    raw = (
        W_CHASE   * xgb_chase +
        W_ARB     * xgb_arb +
        W_LSTM    * lstm_multi.mean() +   # average of 4 heads
        W_ANOMALY * iforest_score
    )
    # Calibrate to [0, 1] using isotonic regression
    return isotonic_calibrator.predict(raw)
```

Risk tiers:
| Score Range | Action                                      |
|-------------|---------------------------------------------|
| 0.0 – 0.3  | No action                                   |
| 0.3 – 0.6  | Soft alert to RG team, log for review       |
| 0.6 – 0.8  | Auto-trigger cooling-off message to player   |
| 0.8 – 1.0  | Hard intervention: stake limits, session cap |

---

## 5. Training Data Sources

| Source                          | What It Provides                                | Refresh     |
|---------------------------------|-------------------------------------------------|-------------|
| Bet transaction DB              | Stakes, odds, outcomes, timestamps              | Real-time   |
| Customer DB                     | Demographics, KYC, account history              | Daily       |
| Session logs (clickstream)      | Page views, login/logout, time-on-site          | Real-time   |
| Deposit/withdrawal ledger       | Financial transactions                          | Real-time   |
| RG analyst labels               | Confirmed harmful behaviour cases               | Weekly      |
| Self-exclusion records          | Ground truth for addiction                       | On-event    |
| Market feed (odds provider)     | Odds movements, market metadata                 | Real-time   |
| Regulatory incident reports     | Historical enforcement cases                    | Quarterly   |

**Label generation strategy:**

```
Positive labels (harmful behaviour):
  1. Analyst-confirmed cases (gold standard, ~500-2000/year)
  2. Self-exclusion within 7 days of behaviour (silver)
  3. Rule-based heuristics as weak labels (bronze):
     - 5+ consecutive losses with monotonically increasing stakes
     - Session > 4 hours with > 50 bets
     - Opposing bets on same event within 60 seconds

Negative labels:
  - Random sample of players with no RG flags in 90-day window
  - Ratio: 1:10 (positive:negative), with SMOTE/class weights for balance
```

---

## 6. Real-Time Inference Strategy

```
                        ┌──────────────┐
  Bet Placed Event ────►│ Kafka Topic  │
                        └──────┬───────┘
                               │
                    ┌──────────▼──────────┐
                    │  Flink Feature Job   │
                    │  - enrich from       │
                    │    feature store     │
                    │  - compute session   │
                    │    aggregates        │
                    └──────────┬──────────┘
                               │
                    ┌──────────▼──────────┐
                    │  Scoring Service     │
                    │  (K8s, 3 replicas)   │
                    │                      │
                    │  XGBoost: ONNX       │
                    │  LSTM: TorchServe    │
                    │  IForest: ONNX       │
                    │  Ensemble: Python    │
                    └──────────┬──────────┘
                               │
                    ┌──────────▼──────────┐
                    │  Risk Decision       │
                    │  Engine              │
                    │  score + rules →     │
                    │  action              │
                    └──────────┬──────────┘
                               │
                    ┌──────────▼──────────┐
                    │  Action Dispatcher   │
                    │  - alert RG team     │
                    │  - message player    │
                    │  - apply limits      │
                    └──────────────────────┘
```

**Latency budget:**

| Stage              | Target p99 |
|--------------------|------------|
| Feature enrichment | 15 ms      |
| XGBoost inference  | 3 ms       |
| LSTM inference     | 12 ms      |
| IForest inference  | 2 ms       |
| Ensemble + decision| 3 ms       |
| **Total**          | **< 50 ms**|

**Serving stack:**
- XGBoost + IForest → export to ONNX, serve via Triton or custom FastAPI with onnxruntime
- LSTM → TorchScript export, TorchServe with dynamic batching
- Feature store → Feast online store (Redis backend) for customer features
- Session features → Flink stateful operators, pushed to scoring service via gRPC

---

## 7. Model Evaluation Metrics

### Primary Metrics (per detection target)

| Metric                  | Why                                                        | Target       |
|-------------------------|------------------------------------------------------------|--------------|
| AUCPR (area under PR)   | Handles class imbalance better than AUROC                  | > 0.65       |
| Precision @ recall=0.8  | "Of flagged cases, how many are real?" at 80% catch rate   | > 0.40       |
| Recall @ precision=0.5  | "How many real cases do we catch?" at 50% precision        | > 0.75       |
| F2-score                | Weights recall 2× over precision (missing harm > false alarm) | > 0.60    |

### Operational Metrics

| Metric                        | Target                                    |
|-------------------------------|-------------------------------------------|
| Alert volume / day            | < 200 (manageable by RG team of 5-10)     |
| Analyst confirmation rate     | > 35% of alerts confirmed as genuine      |
| Mean time to intervention     | < 10 minutes from trigger                 |
| Model drift (PSI)             | < 0.1 on weekly feature distributions     |
| Inference latency p99         | < 50 ms end-to-end                        |

### Evaluation Cadence

```
Daily:   feature drift monitoring (PSI, KL divergence)
Weekly:  compare predicted vs actual outcomes on settled bets
Monthly: full retrain with new labels, A/B test champion vs challenger
Quarterly: deep dive with RG analysts, recalibrate thresholds
```

---

## 8. Handling False Positives

False positives are the biggest operational risk — flagging legitimate high-rollers or sharp bettors as problematic erodes trust and revenue.

### 8.1 Tiered Response (not binary)

Don't block on first flag. Use escalation tiers:

```
Score 0.3-0.6  →  Log only, no player-facing action
Score 0.6-0.8  →  Soft nudge ("You've been playing for 3 hours")
Score 0.8-1.0  →  Hard action only AFTER 2+ triggers in 24h window
```

### 8.2 Contextual Overrides

```python
OVERRIDE_RULES = {
    # High-value verified customers get higher thresholds
    "vip_tier_platinum": threshold * 1.3,

    # Known sharp bettors (legitimate edge, not arb abuse)
    "sharp_bettor_tag": suppress_arb_alerts,

    # Major sporting events = naturally higher stakes
    "event_tier_1_final": threshold * 1.2,
}
```

### 8.3 Human-in-the-Loop Feedback

```
┌──────────┐     ┌──────────────┐     ┌──────────────┐
│ ML Alert  ├────►│ Analyst Queue ├────►│ Confirm /    │
│           │     │ (Jira/custom) │     │ Dismiss      │
└──────────┘     └──────────────┘     └──────┬───────┘
                                              │
                                    ┌─────────▼─────────┐
                                    │ Label Store        │
                                    │ (feeds back into   │
                                    │  training data)    │
                                    └───────────────────┘
```

Every analyst decision becomes a training label. This creates a flywheel:
- More labels → better model → fewer false positives → less analyst fatigue

### 8.4 Precision-Optimized Secondary Model

For the hard-action tier (0.8+), run a second-stage precision-optimized model:

```python
# Stage 1: High-recall model (catch everything suspicious)
stage1_score = ensemble_scorer.predict(features)

if stage1_score >= 0.8:
    # Stage 2: High-precision model (confirm it's real)
    stage2_score = precision_model.predict(features + analyst_features)
    if stage2_score >= 0.7:
        trigger_hard_action()
    else:
        trigger_soft_action()  # downgrade to soft
```

### 8.5 Cooling Period

After a false positive dismissal, suppress re-alerts for that player + pattern for 48 hours. Prevents alert fatigue from the same edge case repeatedly firing.

---

## 9. Production Checklist

```
[ ] Feature store online/offline sync validated (Feast)
[ ] ONNX model exports pass numerical equivalence tests (atol=1e-5)
[ ] Shadow mode: run models for 2 weeks, score but don't act
[ ] A/B framework: champion vs challenger with 10% traffic split
[ ] Circuit breaker: if model latency > 100ms, fall back to rules-only
[ ] Data lineage tracked (dbt + Great Expectations)
[ ] SHAP explanations stored per prediction for audit trail
[ ] GDPR: model inputs anonymized, right-to-erasure pipeline tested
[ ] Monitoring dashboards: Grafana for latency, drift, alert volume
[ ] Runbook: on-call procedures for model degradation alerts
[ ] Regulatory documentation: model cards for each detection module
```

---

## 10. Tech Stack Summary

| Component            | Technology                              |
|----------------------|-----------------------------------------|
| Stream processing    | Apache Flink                            |
| Message bus          | Apache Kafka                            |
| Feature store        | Feast (Redis online, Delta Lake offline)|
| XGBoost serving      | ONNX Runtime / Triton                   |
| LSTM serving         | TorchServe                              |
| Orchestration        | Kubernetes (EKS/GKE)                    |
| Training pipeline    | MLflow + Optuna                         |
| Experiment tracking  | MLflow                                  |
| Monitoring           | Prometheus + Grafana                    |
| Data quality         | Great Expectations                      |
| Explainability       | SHAP                                    |
| CI/CD for models     | GitHub Actions + MLflow Registry        |
