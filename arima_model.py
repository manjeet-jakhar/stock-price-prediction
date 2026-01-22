import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error
import math

# 1. Download stock data
stock = "AAPL"
data = yf.download(stock, start="2018-01-01", end="2024-01-01")

# 2. Use only Close price
df = data[['Close']]
df.dropna(inplace=True)

# 3. Train-test split (80%-20%)
train_size = int(len(df) * 0.8)
train = df.iloc[:train_size]
test = df.iloc[train_size:]

# 4. ARIMA model
model = ARIMA(train, order=(5, 1, 0))
model_fit = model.fit()

# 5. Forecast
forecast = model_fit.forecast(steps=len(test))

# 6. Evaluation
rmse = math.sqrt(mean_squared_error(test, forecast))
print("RMSE:", rmse)

# 7. Plot
plt.figure(figsize=(10,5))
plt.plot(train, label="Training Data")
plt.plot(test, label="Actual Price")
plt.plot(test.index, forecast, label="Predicted Price", color="red")
plt.title("Stock Price Prediction using ARIMA")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.show()
