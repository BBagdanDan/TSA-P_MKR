import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error

from statsmodels.tsa.holtwinters import ExponentialSmoothing

forecast_horizon = 365
results_dir = "results"
os.makedirs(results_dir, exist_ok=True)

candidates = [
    "Oschadbank_USD_2024_2025.xlsx",
    "./Oschadbank_USD_2024_2025.xlsx",
    "../Oschadbank_USD_2024_2025.xlsx",
    os.path.join(os.path.dirname(__file__), "Oschadbank_USD_2024_2025.xlsx"),
    os.path.join(os.path.dirname(__file__), "..", "Oschadbank_USD_2024_2025.xlsx")
]

excel_path = None
for p in candidates:
    if os.path.exists(p):
        excel_path = p
        break

if excel_path is None:
    raise FileNotFoundError("Файл Oschadbank_USD_2024_2025.xlsx не знайдено. Помістіть файл у корінь проєкту або папку src і спробуйте знову.")

df = pd.read_excel(excel_path)
cols = [c.lower() for c in df.columns]
if "date" in cols:
    date_col = df.columns[cols.index("date")]
else:
    date_col = df.columns[0]
if "rate" in cols:
    rate_col = df.columns[cols.index("rate")]
else:
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if len(numeric_cols) == 0:
        raise ValueError("Не знайдено числової колонки для значень.")
    rate_col = numeric_cols[0]

df[date_col] = pd.to_datetime(df[date_col])
df = df.sort_values(date_col).reset_index(drop=True)
df = df.rename(columns={date_col: "date", rate_col: "rate"})
df = df[["date", "rate"]].dropna().reset_index(drop=True)
n = len(df)
t = np.arange(n)

train_size = int(n * 0.8)
train = df.iloc[:train_size].copy()
test = df.iloc[train_size:].copy()


t_train_scaled = train.index.to_numpy() / 365.0
y_train = train["rate"].to_numpy()
poly_deg = 2
poly_coeffs = np.polyfit(t_train_scaled, y_train, deg=poly_deg)
poly_model = np.poly1d(poly_coeffs)

t_all_scaled = np.arange(n + forecast_horizon) / 365.0
mnk_forecast_all = poly_model(t_all_scaled)
mnk_forecast_all = np.maximum(mnk_forecast_all, 0.0001)

history_dates = df["date"].to_list()
future_dates = pd.date_range(start=df["date"].iloc[-1] + pd.Timedelta(days=1), periods=forecast_horizon, freq="D").to_list()
full_dates = history_dates + future_dates

mnk_forecast_full_df = pd.DataFrame({
    "Дата": full_dates,
    "Прогноз_MNK": mnk_forecast_all
})
mnk_forecast_full_df.to_csv(os.path.join(results_dir, "forecast_mnk_full.csv"), index=False)

t_test_scaled = np.arange(train_size, train_size + len(test)) / 365.0
mnk_pred_test = poly_model(t_test_scaled)
mnk_pred_test = np.maximum(mnk_pred_test, 0.0001)

test_mnk_df = pd.DataFrame({
    "Дата": test["date"].values,
    "Факт": test["rate"].values,
    "Прогноз_MNK": mnk_pred_test
})
test_mnk_df.to_csv(os.path.join(results_dir, "test_predictions_mnk.csv"), index=False)

mnk_mae = mean_absolute_error(test["rate"].values, mnk_pred_test)
mnk_rmse = np.sqrt(mean_squared_error(test["rate"].values, mnk_pred_test))


hw_model = ExponentialSmoothing(train["rate"], trend="add", damped_trend=True, seasonal=None)
hw_fit = hw_model.fit(optimized=True)
h_total = len(test) + forecast_horizon
hw_forecast = hw_fit.forecast(h_total)
hw_pred_test = hw_forecast[:len(test)].values
hw_pred_future = hw_forecast[len(test):len(test) + forecast_horizon].values

hw_full = np.concatenate([train["rate"].values, test["rate"].values, hw_pred_future])
hw_full_dates = full_dates
hw_forecast_full_df = pd.DataFrame({
    "Дата": hw_full_dates,
    "Прогноз_HW": hw_full
})
hw_forecast_full_df.to_csv(os.path.join(results_dir, "forecast_hw_full.csv"), index=False)

test_hw_df = pd.DataFrame({
    "Дата": test["date"].values,
    "Факт": test["rate"].values,
    "Прогноз_HW": hw_pred_test
})
test_hw_df.to_csv(os.path.join(results_dir, "test_predictions_hw.csv"), index=False)

hw_mae = mean_absolute_error(test["rate"].values, hw_pred_test)
hw_rmse = np.sqrt(mean_squared_error(test["rate"].values, hw_pred_test))

with open(os.path.join(results_dir, "evaluation_comparison.txt"), "w", encoding="utf-8") as f:
    f.write("Оцінка моделей на тестовій вибірці\n")
    f.write("МНК (поліном 2)\n")
    f.write(f"MAE: {mnk_mae:.4f}\n")
    f.write(f"RMSE: {mnk_rmse:.4f}\n\n")
    f.write("Holt (ETS)\n")
    f.write(f"MAE: {hw_mae:.4f}\n")
    f.write(f"RMSE: {hw_rmse:.4f}\n")

print("=============================")
print("МНК (поліном 2):")
print(f"  MAE : {mnk_mae:.4f}")
print(f"  RMSE: {mnk_rmse:.4f}")
print("=============================")
print("Holt (ETS):")
print(f"  MAE : {hw_mae:.4f}")
print(f"  RMSE: {hw_rmse:.4f}")
print("=============================")


plt.figure(figsize=(12, 6))
plt.plot(df["date"], df["rate"], label="Фактичні дані")
plt.title("Часовий ряд курсу USD — Факт")
plt.xlabel("Дата")
plt.ylabel("Курс, грн")
plt.grid(True)
plt.legend()
plt.savefig(os.path.join(results_dir, "observed_series.png"))
plt.close()

plt.figure(figsize=(14, 6))
plt.plot(df["date"], df["rate"], label="Фактичні дані", color="black")
mnk_future_vals = mnk_forecast_all[-forecast_horizon:]
plt.plot(future_dates, mnk_future_vals, label="MNK (поліном 2) — прогноз 365 днів", color="tab:blue", linewidth=2)
plt.plot(future_dates, hw_pred_future, label="Holt (ETS) — прогноз 365 днів", color="tab:orange", linewidth=2)
plt.title("Порівняння прогнозів на 365 днів")
plt.xlabel("Дата")
plt.ylabel("Курс, грн")
plt.grid(True)
plt.legend()
plt.savefig(os.path.join(results_dir, "comparison_forecast_365.png"))
plt.close()