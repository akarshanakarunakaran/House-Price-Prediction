import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import os

# Load Dataset
df = pd.read_csv("dataset/Housing.csv")

# Display first five rows
print(df.head())

# Check for missing values
print(df.isnull().sum())

# Fill missing values (if any)
df = df.ffill()

# Convert categorical columns into numbers
df = pd.get_dummies(df, drop_first=True)

# Separate Features and Target
X = df.drop("price", axis=1)
y = df["price"]

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train Model
model = LinearRegression()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Performance")
print("Mean Absolute Error:", mae)
print("R2 Score:", r2)

# Create models folder if it doesn't exist
os.makedirs("models", exist_ok=True)

# Save model
joblib.dump(model, "models/house_price_model.pkl")

# Create images folder if it doesn't exist
os.makedirs("images", exist_ok=True)

# Plot Actual vs Predicted
plt.figure(figsize=(8,6))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted House Prices")

plt.savefig("images/comparison.png")
plt.show()

print("\nModel Saved Successfully!")