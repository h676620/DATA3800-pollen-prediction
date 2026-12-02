import pandas as pd

# Load the dataset
df = pd.read_csv(
    "data/full_pollen_and_weather_data_Zurich.csv",
    sep=";"
)

# Rename columns to make them easier to understand
df = df.rename(columns={
    "station_abbr_pollen": "Pollenstasjon",
    "station_abbr_weather": "Værstasjon",
    "master_timestamp": "Tid",
    "timestamp_pollen": "Pollen_tid",
    "timestamp_weather": "Vær_tid",

    "kabetuh0": "Bjørk",
    "khpoach0": "Gress",

    "tre200h0": "Lufttemperatur",
    "fkl010h0": "Vindstyrke",
    "ure200h0": "Luftfuktighet",
    "rre150h0": "Nedbør",

    "sre000h0": "Solskinn",
    "dkl010h0": "Vindretning"
})

# Select the relevant columns
data = df[
    [
        "Tid",
        "Bjørk",
        "Lufttemperatur",
        "Vindstyrke",
        "Luftfuktighet",
        "Solskinn",
        "Nedbør"
    ]
].copy()

# Convert the timestamp column to datetime
data["Tid"] = pd.to_datetime(data["Tid"])

# Create a date column without the time
data["dato"] = data["Tid"].dt.date

# Aggregate hourly data into daily values.
# Count the number of valid hourly measurements for each variable
# so that we can later require at least 20 valid measurements per day.
daglig = data.groupby("dato").agg(
    bjørk_mean=("Bjørk", "mean"),
    bjørk_count=("Bjørk", "count"),

    temperatur_mean=("Lufttemperatur", "mean"),
    temperatur_count=("Lufttemperatur", "count"),

    vind_mean=("Vindstyrke", "mean"),
    vind_count=("Vindstyrke", "count"),

    luftfuktighet_mean=("Luftfuktighet", "mean"),
    luftfuktighet_count=("Luftfuktighet", "count"),

    solskinn_total=("Solskinn", "sum"),
    solskinn_count=("Solskinn", "count"),

    nedbør_total=("Nedbør", "sum"),
    nedbør_count=("Nedbør", "count")
).reset_index()

# Convert the date column to datetime
daglig["dato"] = pd.to_datetime(daglig["dato"])

# Create day-of-year so the model can represent where we are in the pollen season
daglig["dag_i_året"] = daglig["dato"].dt.dayofyear

# Keep only days with at least 20 valid hourly measurements
# for all variables
daglig_gyldige = daglig[
    (daglig["bjørk_count"] >= 20) &
    (daglig["temperatur_count"] >= 20) &
    (daglig["vind_count"] >= 20) &
    (daglig["luftfuktighet_count"] >= 20) &
    (daglig["solskinn_count"] >= 20) &
    (daglig["nedbør_count"] >= 20)
].copy()

# Sort the data chronologically before creating the lag feature
daglig_gyldige = daglig_gyldige.sort_values("dato").copy()

# Inspect the dataset after preprocessing
print("\nSize after preprocessing:")
print(daglig_gyldige.shape)

print(daglig_gyldige.head())

print("\nStatistics:")
print(daglig_gyldige.describe())

# Create a lag feature containing the previous day's birch pollen concentration
daglig_gyldige["bjørk_i_går"] = daglig_gyldige["bjørk_mean"].shift(1)

# Make sure bjørk_i_går actually comes from the previous calendar day
# and not from an earlier available row if a day is missing
daglig_gyldige["i_går"] = daglig_gyldige["dato"].shift(1)

# Keep only rows where bjørk_i_går comes from exactly one day earlier
modell_data = daglig_gyldige[
    daglig_gyldige["i_går"]
    == daglig_gyldige["dato"] - pd.Timedelta(days=1)
].copy()

# The temporary i_går column is no longer needed
modell_data = modell_data.drop(columns=["i_går"])

print(modell_data.head())
print(modell_data.shape)

# Keep only the birch pollen season: March-May
bjork_sesong = modell_data[
    modell_data["dato"].dt.month.between(3, 5)
].copy()


############################################################
# Final XGBoost model
############################################################

# Features were selected during model development using the validation data
features = [
    "bjørk_i_går",
    "temperatur_mean",
    "luftfuktighet_mean",
    "solskinn_total"
]

# Train the final model using both 2023 and 2024
train_data = bjork_sesong[
    bjork_sesong["dato"].dt.year.isin([2023, 2024])
].copy()

# Use 2025 as the final test set
test_data = bjork_sesong[
    bjork_sesong["dato"].dt.year == 2025
].copy()

# Input features (X) and target (y) for training
X_train = train_data[features]
y_train = train_data["bjørk_mean"]

# Input features (X) and target (y) for the final test
X_test = test_data[features]
y_test = test_data["bjørk_mean"]

print("\nNumber of training days (2023 + 2024):", len(train_data))
print("Number of test days (2025):", len(test_data))


from xgboost import XGBRegressor

model = XGBRegressor(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.05,
    objective="reg:squarederror",
    random_state=42
)

# Train the model on 2023 and 2024
model.fit(X_train, y_train)

# Make predictions on the final 2025 test set
y_test_pred = model.predict(X_test)


import numpy as np

# Pollen concentration cannot be negative, so negative predictions are set to 0
y_test_pred = np.maximum(y_test_pred, 0)


############################################################
# Evaluate the model
############################################################

from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    r2_score
)

test_mae = mean_absolute_error(y_test, y_test_pred)
test_rmse = root_mean_squared_error(y_test, y_test_pred)
test_r2 = r2_score(y_test, y_test_pred)

print("\nFINAL TEST - 2025")
print("Test MAE:", test_mae)
print("Test RMSE:", test_rmse)
print("Test R^2:", test_r2)


############################################################
# Plot actual vs. predicted birch pollen in 2025
############################################################

import matplotlib.pyplot as plt

plt.figure(figsize=(12, 6))

# Actual pollen concentrations in 2025
plt.plot(
    test_data["dato"],
    y_test,
    label="Actual pollen"
)

# Model predictions for 2025
plt.plot(
    test_data["dato"],
    y_test_pred,
    label="Predicted pollen"
)

plt.xlabel("Date")
plt.ylabel("Birch pollen concentration")
plt.title("Final test 2025: Actual vs. predicted birch pollen")

plt.legend()

plt.xticks(rotation=45)
plt.tight_layout()

plt.show()