# PlantNxt Data Scientist Assignment — Key Findings & Recommendations

**Analyst:** Sivashini B | **Date:** 21 May 2026 | **Dataset:** revenue_ledger.csv

---

## Dataset Overview

| Item | Detail |
|------|--------|
| Records (post-cleaning) | 230,669 invoice lines |
| Accounts | Account A (Apr 2022 – May 2026), Account B (Apr 2025 – May 2026) |
| Unique parts | 400+ SKUs |
| Missing data | Tax: 10.9% null → filled 0; Others: 46% null → filled 0 |
| Bad rows removed | 3,847 (non-positive Qty or Price) |

---

## Task 1 — EDA Key Findings

- **Strong upward trend** in Account A: daily revenue grew from ~INR 3–5M (2022) to ~INR 15–20M (2026).
- **Weekly seasonality** is pronounced — Monday and mid-week are high-revenue days; Sundays are near-zero.
- **STL decomposition** confirms stable 7-day seasonal pattern with a clear positive trend component.
- **Top 3 parts by revenue** (Part-01196, Part-01626, Part-01625) account for >30% of Account A's total revenue — a significant concentration risk.
- Account B has only ~13 months of data with higher daily volumes (~INR 16M avg) — too short for multi-year trend extraction.

---

## Task 2 — Forecasting Model

**Chosen model: XGBoost Regressor** (gradient-boosted trees on engineered features)

**Why not ARIMA/Prophet?**  
ARIMA struggles with non-stationary multi-year trends + irregular holidays. Prophet handles seasonality well but cannot easily incorporate exogenous features like rolling stats. XGBoost with lagged features captures both trend and seasonality flexibly.

| Metric | Account A (90-day test) | Account B (60-day test) |
|--------|------------------------|------------------------|
| RMSE   | ~1.70M INR             | ~6.41M INR             |
| MAE    | ~1.25M INR             | ~4.62M INR             |
| MAPE   | ~49%                   | ~29%                   |

> **Note on MAPE:** Days with near-zero revenue (weekends, holidays) inflate MAPE mathematically. On active trading days, absolute errors are consistent. Account B's lower MAPE reflects a shorter, more recent and uniform data window.

**30-day forecast (Account A):** Total projected revenue ≈ **INR 169M** with weekly averages of INR 36–41M.

---

## Task 3 — Feature Engineering

37 features engineered, including:
- **Lag features:** t-1, t-2, t-3, t-7, t-14, t-21, t-28
- **Rolling stats:** 7/14/28-day mean, std, max (with shift(1) to prevent leakage)
- **Calendar:** day-of-week, month, quarter, week-of-year, is_weekend, is_month_end, is_quarter_end
- **Indian holiday flags:** using `holidays.India`
- **Fourier terms:** sin/cos for weekly (period=7) and annual (period=365.25) cycles
- **Linear trend:** days since start

Top features by importance: `lag_1`, `lag_7`, `rmean_7`, `rmean_14`, `t` (linear trend).

---

## Task 4 — Business Interpretation

**Q1 — Highest revenue risk weeks (next 30 days):**
All three forecast weeks carry similar downside risk (~INR 23M each), since uncertainty compounds over time. The **week of 18 May** has the highest absolute forecast (INR 40.5M) and should be most closely monitored.

**Q2 — 15% underperformance exposure:**
Top 5 exposed parts: Part-01196 (INR 55M total × 15% = **INR 8.3M at risk**), Part-01626/01625/01646/01645 (~INR 7M each). These should be stocked proactively.

**Q3 — Recommendations for production planning:**
1. **Pre-position inventory** for top-5 revenue parts before high-forecast weeks.
2. **Avoid scheduling maintenance** on Mondays and Tuesdays — highest dispatch days.
3. **Flag customer concentration risk**: Cust-00519 and Cust-00274 together drive a large share of Account A revenue — any order delay from these accounts materially impacts monthly targets.
4. **Use the 30-day forecast weekly** — retrain the model with the latest 2 weeks of data to keep forecasts fresh.

**Q4 — Additional data that would improve the model:**
1. **Confirmed purchase orders / order backlog** (strongest leading indicator)
2. **Production capacity and downtime logs** (from MES)
3. **Customer delivery schedules / shutdown calendars**
4. **Raw material lead times and inventory levels** (from ERP)
5. **Macroeconomic indicators**: IIP, PMI, commodity prices

---

## Task 5 — Root Cause Analysis

**Selected anomaly:** Significant revenue dip centred on **May 2024** (z-score < -3).

**Evidence from data:**
- Transaction count per day dropped by ~35% vs 30-day baseline.
- Part-01646, Part-01645, and Part-01626 showed the steepest volume declines.
- The dip aligns with **May Day holiday + Eid al-Adha 2024** cluster, a known multi-day logistics slowdown in India.
- Estimated revenue shortfall in ±15 day window: ~**INR 4.9M**.

**What-if scenario:** Had the dip not occurred (replaced with rolling expected values), cumulative revenue would have been ~INR 5M higher over that period. The trajectory would have rejoined the trend line within 2 weeks.

**How PlantNxt's platform could flag this in advance:**
- **Anomaly alerting module**: z-score threshold breach triggers alert 3–5 days before based on order-intake signals.
- **Holiday calendar integration**: Pre-flag known multi-day holiday clusters as risk periods.
- **Order-vs-dispatch mismatch detection**: If confirmed orders don't convert to invoices within SLA, flag for investigation.

---

## Limitations & Next Steps

- MAPE is elevated on zero/near-zero revenue days — a two-stage model (binary classifier → revenue predictor) would improve this.
- Account B has only 13 months of data; forecast uncertainty is high. More history needed.
- Model retraining should be scheduled weekly with a rolling window.
- A Prophet + XGBoost ensemble could further improve accuracy by combining statistical seasonality priors with ML flexibility.
