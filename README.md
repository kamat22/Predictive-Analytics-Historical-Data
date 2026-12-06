# Predictive Analytics Using Historical Data

## Overview
This project builds a predictive analytics pipeline to forecast future sales trends using 4 years of historical monthly data, incorporating upward growth trends, seasonal patterns, and marketing spend.

## Workflow
1. **Historical Data Preparation:** Structured 48 months of historical sales and marketing expenditure data with cyclical seasonal encoding (`Month_Sin`, `Month_Cos`).
2. **Time-Aware Train-Test Split:** Trained models on the first 36 months and validated accuracy on the most recent 12 months.
3. **Predictive Modeling & Evaluation:** Trained and compared **Linear Regression** and **Random Forest Regressor** using Mean Absolute Error (MAE) and $R^2$ score.
4. **Future Trend Forecasting:** Projected sales trends for the upcoming 6 months and generated visual trend charts.

## How to Run
```bash
pip install numpy pandas matplotlib scikit-learn
python predictive_analytics.py
```
