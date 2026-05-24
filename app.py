import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# PAGE TITLE
st.title("🏠 Pune House Price Prediction")

# LOAD DATA
df = pd.read_excel("pune update 0.4.xlsx")

# REMOVE UNWANTED COLUMNS
df = df.loc[:, ~df.columns.str.contains("Unnamed")]

# TARGET VARIABLE
y = df["Price"]

# FEATURES
X = df.drop("Price", axis=1)

# CONVERT CATEGORICAL DATA
X = pd.get_dummies(X, drop_first=True)

# HANDLE MISSING VALUES
X = X.fillna(X.median(numeric_only=True))

# TRAIN TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# TRAIN MODEL
model = LinearRegression()
model.fit(X_train, y_train)

# PREDICTIONS
y_pred = model.predict(X_test)

# EVALUATION
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

# DISPLAY METRICS
st.header("📊 Model Performance")

st.write(f"### RMSE: ₹ {rmse:,.2f}")
st.write(f"### R² Score: {r2:.2f}")

# USER INPUT SECTION
st.header("🏡 Enter House Details")

area = st.number_input("Built Up Area (sq.ft)", min_value=100)

bedrooms = st.number_input("Bedrooms", min_value=1)

bathrooms = st.number_input("Bathrooms", min_value=1)

covered_parking = st.number_input("Covered Parking", min_value=0)

# PREDICT BUTTON
if st.button("Predict Price"):

    new_house = {
        "Built Up Area (sq.ft)": area,
        "Bedrooms": bedrooms,
        "Bathrooms": bathrooms,
        "Covered Parking": covered_parking
    }

    new_df = pd.DataFrame([new_house])

    # MATCH TRAINING COLUMNS
    new_df = pd.get_dummies(new_df)
    new_df = new_df.reindex(columns=X.columns, fill_value=0)

    # PREDICT
    prediction = model.predict(new_df)[0]

    st.success(f"🏠 Estimated House Price: ₹ {prediction:,.2f}")