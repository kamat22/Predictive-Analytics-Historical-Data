import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Generate Historical Monthly Sales Data (4 Years = 48 Months)
np.random.seed(42)
months = pd.date_range(start="2022-01-01", periods=48, freq="MS")
time_index = np.arange(1, 49)

trend = 50000 + (time_index * 1200)
seasonality = 8000 * np.sin(2 * np.pi * time_index / 12)
marketing_spend = np.random.uniform(5000, 15000, size=48)
noise = np.random.normal(0, 2500, size=48)

sales = np.round(trend + seasonality + (1.8 * marketing_spend) + noise, 2)

df = pd.DataFrame({
    "Date": months,
    "Month_Index": time_index,
    "Month": months.month,
    "Marketing_Spend": np.round(marketing_spend, 2),
    "Historical_Sales": sales
})

# Feature Engineering (Cyclical Seasonality)
df["Month_Sin"] = np.sin(2 * np.pi * df["Month"] / 12)
df["Month_Cos"] = np.cos(2 * np.pi * df["Month"] / 12)

# 2. Train-Test Split (First 36 months for training, last 12 months for testing)
features = ["Month_Index", "Marketing_Spend", "Month_Sin", "Month_Cos"]
X = df[features]
y = df["Historical_Sales"]

X_train, X_test = X.iloc[:36], X.iloc[36:]
y_train, y_test = y.iloc[:36], y.iloc[36:]

# 3. Train Models (Linear Regression & Random Forest)
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
lr_preds = lr_model.predict(X_test)

rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_preds = rf_model.predict(X_test)

print("--- Model Evaluation on Test Set (Last 12 Months) ---")
print(f"Linear Regression -> MAE: {mean_absolute_error(y_test, lr_preds):.2f}, R2: {r2_score(y_test, lr_preds):.3f}")
print(f"Random Forest     -> MAE: {mean_absolute_error(y_test, rf_preds):.2f}, R2: {r2_score(y_test, rf_preds):.3f}")

# 4. Forecast Next 6 Months Future Trends
future_dates = pd.date_range(start="2026-01-01", periods=6, freq="MS")
future_index = np.arange(49, 55)
future_df = pd.DataFrame({
    "Date": future_dates,
    "Month_Index": future_index,
    "Month": future_dates.month,
    "Marketing_Spend": [11000, 11500, 12000, 12500, 13000, 13500],
})
future_df["Month_Sin"] = np.sin(2 * np.pi * future_df["Month"] / 12)
future_df["Month_Cos"] = np.cos(2 * np.pi * future_df["Month"] / 12)

future_df["Forecasted_Sales"] = np.round(lr_model.predict(future_df[features]), 2)
print("\n--- 6-Month Future Sales Forecast ---")
print(future_df[["Date", "Marketing_Spend", "Forecasted_Sales"]])

# Save outputs
df.to_csv("historical_sales_data.csv", index=False)
future_df[["Date", "Marketing_Spend", "Forecasted_Sales"]].to_csv("future_sales_forecast.csv", index=False)

# 5. Visualization
plt.figure(figsize=(12, 5))
plt.plot(df["Date"], df["Historical_Sales"], label="Historical Sales (2022–2025)", marker="o")
plt.plot(df["Date"].iloc[36:], lr_preds, label="Test Predictions (Linear Regression)", linestyle="--")
plt.plot(future_df["Date"], future_df["Forecasted_Sales"], label="Future 6-Month Forecast (2026)", marker="s", linewidth=2)
plt.title("Predictive Analytics: Historical Sales & Future Trend Forecast")
plt.xlabel("Date")
plt.ylabel("Sales ($)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("sales_forecast_chart.png", dpi=300)
print("\nForecast files and chart saved successfully.")
