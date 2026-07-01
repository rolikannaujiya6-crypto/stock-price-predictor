import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Download stock data
data = yf.download("AAPL", start="2020-01-01", end="2024-12-31")

# Keep only Close price
data = data[['Close']]

# Create prediction column
data['Prediction'] = data['Close'].shift(-1)

# Remove last row
data = data[:-1]

X = data[['Close']]
y = data['Prediction']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Plot
plt.figure(figsize=(10,5))
plt.plot(y_test.values, label="Actual")
plt.plot(predictions, label="Predicted")
plt.title("Stock Price Prediction")
plt.xlabel("Days")
plt.ylabel("Price")
plt.legend()

plt.savefig("stock_prediction.png")
plt.show()

print("Model Score:", model.score(X_test, y_test))