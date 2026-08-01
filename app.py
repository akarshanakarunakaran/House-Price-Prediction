import pandas as pd
import joblib

# Load trained model
model = joblib.load("models/house_price_model.pkl")

print("====== House Price Prediction ======")

# User Inputs
area = int(input("Enter Area (sq.ft): "))
bedrooms = int(input("Enter Bedrooms: "))
bathrooms = int(input("Enter Bathrooms: "))
stories = int(input("Enter Stories: "))
parking = int(input("Enter Parking Spaces: "))

# Create input dataframe
data = pd.DataFrame({
    "area": [area],
    "bedrooms": [bedrooms],
    "bathrooms": [bathrooms],
    "stories": [stories],
    "parking": [parking]
})

# Add missing columns with 0
model_features = model.feature_names_in_

for col in model_features:
    if col not in data.columns:
        data[col] = 0

# Arrange columns correctly
data = data[model_features]

# Predict
prediction = model.predict(data)

print("\nPredicted House Price: ₹{:,.2f}".format(prediction[0]))