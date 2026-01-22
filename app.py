import streamlit as st
import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# -------------------------------
# Streamlit Page Config
# -------------------------------
st.set_page_config(page_title="Stock Price Prediction", layout="centered")
st.title("📈 Stock Price Prediction using LSTM")

# -------------------------------
# User Input
# -------------------------------
ticker = st.text_input("Enter Stock Ticker (e.g. AAPL, MSFT, TSLA)", "AAPL")
start_date = "2015-01-01"
end_date = "2024-01-01"

# -------------------------------
# Fetch Data
# -------------------------------
@st.cache_data
def load_data(ticker):
    data = yf.download(ticker, start=start_date, end=end_date)
    return data

data = load_data(ticker)

if data.empty:
    st.error("❌ No data found. Check stock ticker.")
    st.stop()

st.subheader("Historical Stock Data")
st.write(data.tail())

# -------------------------------
# Prepare Data
# -------------------------------
close_prices = data[['Close']].values

scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(close_prices)

def create_dataset(dataset, time_step=60):
    X, y = [], []
    for i in range(time_step, len(dataset)):
        X.append(dataset[i-time_step:i, 0])
        y.append(dataset[i, 0])
    return np.array(X), np.array(y)

X, y = create_dataset(scaled_data)

X = X.reshape(X.shape[0], X.shape[1], 1)

# -------------------------------
# Build LSTM Model
# -------------------------------
model = Sequential()
model.add(LSTM(50, return_sequences=True, input_shape=(X.shape[1], 1)))
model.add(LSTM(50))
model.add(Dense(1))

model.compile(optimizer='adam', loss='mean_squared_error')

with st.spinner("Training LSTM Model..."):
    model.fit(X, y, epochs=5, batch_size=32, verbose=0)

# -------------------------------
# Prediction
# -------------------------------
predicted_prices = model.predict(X)
predicted_prices = scaler.inverse_transform(predicted_prices)

actual_prices = scaler.inverse_transform(y.reshape(-1, 1))

# -------------------------------
# Plot
# -------------------------------
st.subheader("📊 Actual vs Predicted Prices")

fig = plt.figure(figsize=(10, 5))
plt.plot(actual_prices, label="Actual Price")
plt.plot(predicted_prices, label="Predicted Price")
plt.legend()
st.pyplot(fig)
