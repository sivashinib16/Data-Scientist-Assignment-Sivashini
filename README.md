# PlantNxt Data Scientist Assignment

## Repository Structure

```
├── PlantNxt_DS_Assignment.ipynb   ← Main Jupyter notebook (all 5 tasks)
├── plantnxt_solution.py           ← Equivalent Python script (runs end-to-end)
├── revenue_ledger.csv             ← Input dataset (place here before running)
├── Summary.md                     ← 2-page business summary
├── requirements.txt               ← Python dependencies
├── README.md                      ← This file
└── figures/                       ← Auto-generated charts (12 PNG files)
```

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run as Python script
python plantnxt_solution.py

# OR open the notebook
jupyter notebook PlantNxt_DS_Assignment.ipynb
```

## Model Summary

- **Primary model:** XGBoost Regressor with 37 engineered features
- **Train/test split:** Last 90 days held out for Account A (no data leakage)
- **Account A MAPE:** ~49% (inflated by zero-revenue days; absolute MAE ≈ INR 1.25M)
- **Account B MAPE:** ~29%
- **30-day forecast:** INR 169M total for Account A

## Key Findings

1. Strong upward revenue trend for Account A (2022–2026)
2. Clear 7-day seasonality; Monday/mid-week are peak dispatch days
3. Top 5 parts drive >30% of revenue — concentration risk
4. May 2024 anomaly (holiday cluster) caused ~INR 4.9M revenue shortfall
5. 30-day forecast: week of 18 May has highest revenue with largest uncertainty band
