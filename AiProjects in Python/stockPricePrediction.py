import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

ticker = 'SOL-USD'
raw_data = yf.download(ticker, period='1y')

print("Available columns:", raw_data.columns.tolist())
print("Data shape:", raw_data.shape)

# Extract Close price SAFEST way
if raw_data.empty:
    print("No data downloaded. Try different ticker/period.")
    exit()

# Get Close column (handles ALL cases)
data = raw_data[['Close']].dropna()  # ONE LINE!
print("Data loaded successfully. Shape:", data.shape)



print("Data loaded successfully. Shape:", data.shape)

# Rest uncLhanged
data['Lag1'] = data['Close'].shift(1)
data['Lag5'] = data['Close'].shift(5)
data['MA10'] = data['Close'].rolling(10).mean()
data.dropna(inplace=True)

X = data[['Lag1', 'Lag5', 'MA10']]
y = data['Close']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
print(f"RMSE: ${rmse:.2f}, R²: {r2:.4f}")

plt.figure(figsize=(12,6))
plt.plot(y_test.index, y_test.values, label='Actual', linewidth=2)
plt.plot(y_test.index, y_pred, label='Predicted', linewidth=2)
plt.title(f'{ticker} Stock Price Prediction')
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

print(f"Next day prediction: ${model.predict(X.iloc[-1:].values)[0]:.2f}")
