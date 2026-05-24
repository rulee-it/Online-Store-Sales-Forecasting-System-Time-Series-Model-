import streamlit as st
import pandas as pd
import numpy as np
from prophet import Prophet
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load data
data = pd.read_csv("train.csv")
data['Order Date'] = pd.to_datetime(data['Order Date'], dayfirst=True)

# Preprocess
daily_sales = data.groupby('Order Date')['Sales'].sum().reset_index()
daily_sales.columns = ['ds', 'y']

daily_sales.set_index('ds', inplace=True)
monthly_sales = daily_sales.resample('ME').sum().reset_index()

# Split
train = monthly_sales[:-6]
test = monthly_sales[-6:]

# ===== Prophet =====
model_p = Prophet()
model_p.fit(train)

future_p = model_p.make_future_dataframe(periods=6, freq='ME')
forecast_p = model_p.predict(future_p)

pred_p = forecast_p[['ds', 'yhat']].tail(6).set_index('ds')
test_p = test.set_index('ds')

# ===== ARIMA =====
model_a = ARIMA(train['y'], order=(1,1,1))
model_a_fit = model_a.fit()

forecast_a = model_a_fit.forecast(steps=6)

pred_a = pd.DataFrame({
    'ds': test['ds'],
    'yhat': forecast_a
}).set_index('ds')

# ===== Metrics =====
mae_p = mean_absolute_error(test_p['y'], pred_p['yhat'])
rmse_p = np.sqrt(mean_squared_error(test_p['y'], pred_p['yhat']))

mae_a = mean_absolute_error(test_p['y'], pred_a['yhat'])
rmse_a = np.sqrt(mean_squared_error(test_p['y'], pred_a['yhat']))

# Mean of actual values
mean_actual = test['y'].mean()

# Accuracy calculation
accuracy_p = (1 - (mae_p / mean_actual)) * 100
accuracy_a = (1 - (mae_a / mean_actual)) * 100

st.write(f"Prophet Accuracy: {accuracy_p:.2f}%")
st.write(f"ARIMA Accuracy: {accuracy_a:.2f}%")



# ===== UI =====
st.title("📊 Sales Forecast Comparison")

st.subheader("Model Performance")

st.write(f"Prophet MAE: {mae_p:.2f}")
st.write(f"Prophet RMSE: {rmse_p:.2f}")

st.write(f"ARIMA MAE: {mae_a:.2f}")
st.write(f"ARIMA RMSE: {rmse_a:.2f}")

#DROPDOWN FOR MODEL SELECTION
model_choice = st.selectbox(
    "Select Model",
    ["Both", "Prophet", "ARIMA"]
)


#CHART SECTION
chart_data = pd.DataFrame({
    "Date": test['ds'],
    "Actual": test['y'].values,
    "Prophet": pred_p['yhat'].values,
    "ARIMA": pred_a['yhat'].values
})

# Set Date as index (THIS FIXES X-AXIS)
chart_data.set_index("Date", inplace=True)

# Plot
if model_choice == "Prophet":
    st.line_chart(chart_data[["Actual", "Prophet"]])

elif model_choice == "ARIMA":
    st.line_chart(chart_data[["Actual", "ARIMA"]])

else:
    st.line_chart(chart_data)
#CHART SECTION END


st.subheader("Model Accuracy")

st.write(f"Prophet Accuracy: {accuracy_p:.2f}%")
st.write(f"ARIMA Accuracy: {accuracy_a:.2f}%")