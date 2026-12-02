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
        "Gress",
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
# Count the number of valid hourly measurements for each variable.
daglig = data.groupby("dato").agg(
    gress_mean=("Gress", "mean"),
    gress_count=("Gress", "count"),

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

# Create day-of-year.
# This feature is kept in the dataset, but is not used in the final model.
daglig["dag_i_året"] = daglig["dato"].dt.dayofyear


# Keep only days with at least 20 valid hourly measurements
# for all variables
daglig_gyldige = daglig[
    (daglig["gress_count"] >= 20) &
    (daglig["temperatur_count"] >= 20) &
    (daglig["vind_count"] >= 20) &
    (daglig["luftfuktighet_count"] >= 20) &
    (daglig["solskinn_count"] >= 20) &
    (daglig["nedbør_count"] >= 20)
].copy()

# Sort the data chronologically
daglig_gyldige = daglig_gyldige.sort_values("dato").copy()

# Inspect the dataset after preprocessing
print("\nSize after preprocessing:")
print(daglig_gyldige.shape)

print("\nStatistics:")
print(daglig_gyldige.describe())


# Create a lag feature containing the previous day's grass pollen concentration
daglig_gyldige["gress_i_går"] = daglig_gyldige["gress_mean"].shift(1)

# Store the date from the previous row
daglig_gyldige["i_går"] = daglig_gyldige["dato"].shift(1)

# Keep only rows where the previous row is actually the previous calendar day
modell_data = daglig_gyldige[
    daglig_gyldige["i_går"]
    == daglig_gyldige["dato"] - pd.Timedelta(days=1)
].copy()

# The temporary i_går column is no longer needed
modell_data = modell_data.drop(columns=["i_går"])


# Keep only the grass pollen season: April-September
gress_sesong = modell_data[
    modell_data["dato"].dt.month.between(4, 9)
].copy()


############################################################
# Final XGBoost model
############################################################

# Features selected during model development using the validation data
features = [
    "gress_i_går",
    "luftfuktighet_mean",
    "temperatur_mean",
    "solskinn_total"
]


############################################################
# Train: 2023 + 2024 + 2025
# Final test: 2026
############################################################

train_data = gress_sesong[
    gress_sesong["dato"].dt.year.isin([2023, 2024, 2025])
].copy()

test_data = gress_sesong[
    gress_sesong["dato"].dt.year == 2026
].copy()


# Input features (X) and target (y) for training
X_train = train_data[features]
y_train = train_data["gress_mean"]

# Input features (X) and target (y) for the final test
X_test = test_data[features]
y_test = test_data["gress_mean"]


print("\nNumber of training days (2023 + 2024 + 2025):", len(train_data))
print("Number of test days (2026):", len(test_data))


############################################################
# Train the final model
############################################################

from xgboost import XGBRegressor

model = XGBRegressor(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.1,
    objective="reg:squarederror",
    random_state=42
)

model.fit(X_train, y_train)


# Make predictions on the final 2026 test set
y_test_pred = model.predict(X_test)

import numpy as np

# Pollen concentration cannot be negative, so negative predictions are set to 0
y_test_pred = np.maximum(y_test_pred, 0)


############################################################
# Evaluate the model
############################################################

from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

test_mae = mean_absolute_error(y_test, y_test_pred)
test_rmse = root_mean_squared_error(y_test, y_test_pred)
test_r2 = r2_score(y_test, y_test_pred)


print("\nFINAL TEST - 2026")
print("Test MAE:", test_mae)
print("Test RMSE:", test_rmse)
print("Test R^2:", test_r2)


############################################################
# Plot actual vs. predicted grass pollen in 2026
############################################################

import matplotlib.pyplot as plt

plt.figure(figsize=(12, 6))

# Actual pollen concentrations in 2026
plt.plot(
    test_data["dato"],
    y_test,
    label="Actual pollen"
)

# Model predictions for 2026
plt.plot(
    test_data["dato"],
    y_test_pred,
    label="Predicted pollen"
)

plt.xlabel("Date")
plt.ylabel("Grass pollen concentration")
plt.title("Final test 2026: Actual vs. predicted grass pollen")

plt.legend()

plt.xticks(rotation=45)
plt.tight_layout()

plt.show()