import pandas as pd
import matplotlib.pyplot as plt
# Load dataset
data = pd.read_csv("train.csv")

# Check columns
print("Columns:", data.columns)

# Convert Order Date to datetime
data['Order Date'] = pd.to_datetime(data['Order Date'], dayfirst=True)

# Group by Order Date and sum Sales
daily_sales = data.groupby('Order Date')['Sales'].sum().reset_index()

# Rename columns for clarity
daily_sales.columns = ['Date', 'Sales']

# Sort by date
daily_sales = daily_sales.sort_values('Date')

#print(daily_sales.head())

# Convert Date to index
daily_sales.set_index('Date', inplace=True)

# Resample to Monthly sales
monthly_sales = daily_sales.resample('ME').sum()

print(monthly_sales.head())

# Reset index
monthly_sales = monthly_sales.reset_index()

# Rename columns for Prophet
monthly_sales.columns = ['ds', 'y']

# 🔥 ADD ADF TEST HERE
from statsmodels.tsa.stattools import adfuller

result = adfuller(monthly_sales['y'])

print("ADF Statistic:", result[0])
print("p-value:", result[1])

# Apply differencing
monthly_sales['y_diff'] = monthly_sales['y'].diff()

# Remove NaN values
monthly_sales_diff = monthly_sales.dropna()

print(monthly_sales_diff.head())

from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

# ACF plot
plt.figure(figsize=(12,5))
plot_acf(monthly_sales_diff['y_diff'], lags=20)
plt.title("ACF Plot")
plt.show()

# PACF plot
plt.figure(figsize=(12,5))
plot_pacf(monthly_sales_diff['y_diff'], lags=20)
plt.title("PACF Plot")
plt.show()


from statsmodels.tsa.arima.model import ARIMA

# Build ARIMA model
model_arima = ARIMA(monthly_sales['y'], order=(1,1,1))

# Train model
model_arima_fit = model_arima.fit()

print(model_arima_fit.summary())

#ARIMA 
# Forecast next 6 months
forecast_arima = model_arima_fit.forecast(steps=6)

print("ARIMA Forecast:")
print(forecast_arima)

plt.figure(figsize=(12,5))

# Actual data
plt.plot(monthly_sales['ds'], monthly_sales['y'], label='Actual Sales')

# Future dates
future_dates = pd.date_range(start=monthly_sales['ds'].iloc[-1], periods=7, freq='ME')[1:]

# Forecast plot
plt.plot(future_dates, forecast_arima, label='ARIMA Forecast', color='red')

plt.title("ARIMA Sales Forecast")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()

plt.show()



#PROPHET MODEL
from prophet import Prophet

# Initialize model
model = Prophet()

# Train
model.fit(monthly_sales)


# Create future dates (next 6 months)
future = model.make_future_dataframe(periods=6, freq='ME')

# Predict
forecast = model.predict(future)

print(forecast[['ds', 'yhat']].tail())


#model.plot(forecast)
#plt.title("Sales Forecast")
#plt.show()

fig = model.plot_components(forecast)
plt.title("Sales Forecast")
plt.xlabel("Date")
plt.ylabel("Value")

plt.show()

print(monthly_sales.head())

# ===== ACTUAL DATA PLOT =====
plt.figure(figsize=(12,5))
plt.plot(monthly_sales['ds'], monthly_sales['y'])
plt.title("Monthly Sales Over Time")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.show()

#plotting forecast
fig = model.plot(forecast)

# Add labels manually
plt.plot(forecast['ds'], forecast['yhat'], label='Predicted Sales (yhat)', color='blue')
plt.scatter(monthly_sales['ds'], monthly_sales['y'], label='Actual Sales', color='black')

# Confidence interval
plt.fill_between(
    forecast['ds'],
    forecast['yhat_lower'],
    forecast['yhat_upper'],
    color='blue',
    alpha=0.2,
    label='Confidence Interval'
)

# Titles and labels
plt.title("Sales Forecast")
plt.xlabel("Date")
plt.ylabel("Sales")

# 🔥 THIS ADDS THE BOX IN CORNER
plt.legend()

plt.show()

# ===== MODEL COMPARISON DASHBOARD =====
plt.figure(figsize=(14,6))

# Plot all together
plt.plot(test['ds'], test['y'], label='Actual Sales', color='black', linewidth=2)
plt.plot(pred_p.index, pred_p['yhat'], label='Prophet Forecast', color='blue')
plt.plot(pred_a.index, pred_a['yhat'], label='ARIMA Forecast', color='red')

plt.title("Model Comparison Dashboard")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()

plt.show()


# Print metrics nicely
print("\n===== MODEL COMPARISON =====")
print(f"Prophet MAE  : {mae_p:.2f}")
print(f"Prophet RMSE : {rmse_p:.2f}")

print(f"\nARIMA MAE    : {mae_a:.2f}")
print(f"ARIMA RMSE   : {rmse_a:.2f}")

# Mean of actual values
mean_actual = test['y'].mean()

# Accuracy calculation
accuracy_p = (1 - (mae_p / mean_actual)) * 100
accuracy_a = (1 - (mae_a / mean_actual)) * 100

print("\n===== ACCURACY =====")
print(f"Prophet Accuracy: {accuracy_p:.2f}%")
print(f"ARIMA Accuracy: {accuracy_a:.2f}%")