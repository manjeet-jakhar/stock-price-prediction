import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# -----------------------------
# 1. Download stock data
# -----------------------------
stock = "AAPL"

df = yf.download(
    tickers=stock,
    start="2018-01-01",
    end="2024-01-01",
    progress=False
)

# -----------------------------
# 2. Check if data downloaded
# -----------------------------
if df.empty:
    raise ValueError("❌ Stock data download failed. Try again later or check internet.")

# -----------------------------
# 3. Use Close price only
# -----------------------------
close_prices = df[['Close']].dropna().values

# -----------------------------
# 4. Scale data
# -----------------------------
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(close_prices)

# -----------------------------
# 5. Create dataset
# -----------------------------
X_train, y_train = [], []
window_size = 60

for i in range(window_size, len(scaled_data)):
    X_train.append(scaled_data[i-window_size:i, 0])
    y_train.append(scaled_data[i, 0])

X_train, y_train = np.array(X_train), np.array(y_train)

X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)

# -----------------------------
# 6. Build LSTM model
# -----------------------------
model = Sequential([
    LSTM(50, return_sequences=True, input_shape=(X_train.shape[1], 1)),
    LSTM(50),
    Dense(1)
])

model.compile(optimizer="adam", loss="mean_squared_error")

# -----------------------------
# 7. Train
# -----------------------------
model.fit(X_train, y_train, epochs=10, batch_size=32)

# -----------------------------
# 8. Predict next 30 days
# -----------------------------
test_data = scaled_data[-(window_size + 30):]

X_test = []
for i in range(window_size, len(test_data)):
    X_test.append(test_data[i-window_size:i, 0])

X_test = np.array(X_test).reshape(-1, window_size, 1)

predicted = model.predict(X_test)
predicted = scaler.inverse_transform(predicted)

# -----------------------------
# 9. Plot
# -----------------------------
plt.figure(figsize=(10,5))
plt.plot(df['Close'], label="Actual Price")
plt.plot(df.index[-len(predicted):], predicted, label="Predicted Price", color="red")
plt.title("Stock Price Prediction using LSTM")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.show()

