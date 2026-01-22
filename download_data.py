import yfinance as yf
import os

os.makedirs("data", exist_ok=True)

stock = yf.download("AAPL", start="2015-01-01", end="2024-01-01")
stock.to_csv("data/stock.csv")

print("Stock data downloaded successfully!")
