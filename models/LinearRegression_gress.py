import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error, ConfusionMatrixDisplay

#Divide the pollen amount into three categories
def pollenklasse(verdi):
    if verdi < 20:
        return "lav"
    elif verdi < 50:
        return "moderat"
    else:
        return "høy"

#Load pollen and weather data
df = pd.read_csv("data/full_pollen_and_weather_data_Zurich.csv", sep=";")
df["master_timestamp"] = pd.to_datetime(df["master_timestamp"])
df["dato"] = df["master_timestamp"].dt.date

#Rename the columns to make it easier to understand what they represent
df = df.rename(columns={
    "kabetuh0": "bjørk",
    "khpoach0": "gress",
    "tre200h0": "temperatur",
    "fkl010h0": "vind",
    "ure200h0": "luftfuktighet",
    "rre150h0": "nedbør",
    "sre000h0": "solskinn"
})

#Aggregate (combine/summarize) the data to one value per day. We do this because we want to predict daily pollen levels, not hourly levels.
#We want to find the mean for grass pollen, temperature, wind and humidity
#We want to find the sum for precipitation
#We want to count the number of valid measurements per day for each variable
daglig = df.groupby("dato").agg(
    gress_snitt=("gress", "mean"),
    gress_antall=("gress", "count"),
    temp_snitt=("temperatur", "mean"),
    temp_antall=("temperatur", "count"),
    vind_snitt=("vind", "mean"),
    vind_antall=("vind", "count"),
    luftfukt_snitt=("luftfuktighet", "mean"),
    luftfukt_antall=("luftfuktighet", "count"),
    nedbør_sum=("nedbør", "sum"),
    nedbør_antall=("nedbør", "count"),
    solskinn_sum=("solskinn", "sum"),
    solskinn_antall=("solskinn", "count")
).reset_index()

daglig["dato"] = pd.to_datetime(daglig["dato"])

#Remove days with fewer than 20 valid hourly measurements for each feature.
MIN_MALINGER = 20
gyldig = (
    (daglig["gress_antall"] >= MIN_MALINGER) &
    (daglig["temp_antall"] >= MIN_MALINGER) &
    (daglig["luftfukt_antall"] >= MIN_MALINGER) &
    (daglig["solskinn_antall"] >= MIN_MALINGER)
)
print(f"Antall gyldige dager etter filtrering: {gyldig.sum()} av {len(daglig)}")

#Invalid days are set to NaN instead of being removed. This is done so that "yesterday" is always the previous calendar day.
verdi_kolonner = ["gress_snitt", "temp_snitt", "luftfukt_snitt", "solskinn_sum"]
daglig.loc[~gyldig, verdi_kolonner] = np.nan
daglig = daglig.set_index("dato")[verdi_kolonner].asfreq("D").reset_index()

#Add a column for the day of the year. This gives each day a number (i.e. 1-365) that we can use as a predictor in the model. This is useful because pollen levels often vary throughout the year.
daglig["dag_i_året"] = daglig["dato"].dt.dayofyear

#Yesterday's pollen
daglig = daglig.sort_values("dato").reset_index(drop=True)
daglig["gress_i_går"] = daglig["gress_snitt"].shift(1)

#Features that will be used
features = ["temp_snitt", "luftfukt_snitt",  "solskinn_sum", "gress_i_går"]

#Target = today's pollen levels
target = "gress_snitt"

#Remove days where something is missing.  We do this beacuse LinearRegression cannot handle NaN values. Earlier in the code we set invalid days to NaN, but this was only done so that "yesterday" would be the previous calendar day, but we don't need those for anything else.
daglig = daglig.dropna(subset=features + [target]).reset_index(drop=True)

#The grass season runs from April to September. We want to predict pollen levels during this period, so we filter out the rest of the months.
gress_sesong = daglig[daglig["dato"].dt.month.between(4, 9)]

#Split into training, validation and test sets. We use 2023 and 2024 for training, 2025 for validation and 2026 for testing.
gress_sesong["år"] = gress_sesong["dato"].dt.year

trening = gress_sesong[gress_sesong["år"].isin([2023, 2024])]
validering = gress_sesong[gress_sesong["år"] == 2025]
test = gress_sesong[gress_sesong["år"] == 2026]

X_trening, y_trening = trening[features], trening[target]
X_validering, y_validering = validering[features], validering[target]
X_test, y_test = test[features], test[target]

print(f"Trening: {len(X_trening)} dager, Validering: {len(X_validering)} dager, Test: {len(X_test)} dager")

#Train a linear regression model on the training set
modell = LinearRegression()
modell.fit(X_trening, y_trening)

#Evaluate the model on the validation set. Here we use R2 score, RMSE and MAE
#R2 score is a measure of how well the model explains the variation in the data. An R2 score of 1 means that the model explains all variation, while an R2 score of 0 means that the model explains none of the variation. 
#MAE is a measure of how far the models predictions are from the actual values. A low MAE means that the model predicts well, while a high MAE means that the model predicts poorly.
#RMSE is a measure of how far the model's predictions are from the actual values, but gives more weight to larger errors. A low RMSE means that the model predicts well, while a high RMSE means that the model predicts poorly.
validering_prediksjoner = modell.predict(X_validering)
print("\n--- Validering (2025) ---")
print("MAE:", mean_absolute_error(y_validering, validering_prediksjoner))
print("R2:", r2_score(y_validering, validering_prediksjoner))
print("RMSE:", root_mean_squared_error(y_validering, validering_prediksjoner))

#Mean pollen in the validation period, to judge how large the MAE is realtive to the average pollen level. This gives us a better understanding of how well the model predicts the pollen levels
print("Snitt pollen i valideringen:", y_validering.mean())


#Train the model on both the training and the validation set
X_final = pd.concat([X_trening, X_validering])
y_final = pd.concat([y_trening, y_validering])
final_modell = LinearRegression()
final_modell.fit(X_final, y_final)

#Then evaluate on the test set. This is only done once, and must be done last
test_prediksjoner = final_modell.predict(X_test)
test_prediksjoner = np.maximum(test_prediksjoner, 0)  #pollen cannot be negative
print("\n--- Test (2026) ---")
print("MAE:", mean_absolute_error(y_test, test_prediksjoner))
print("R2:", r2_score(y_test, test_prediksjoner))
print("RMSE:", root_mean_squared_error(y_test, test_prediksjoner))

#Check how well the model is at predicting high pollen levels
grense = 50
faktisk_høy_test = (y_test > grense).to_numpy()
prediksjon_høy_test = test_prediksjoner > grense

treff = (faktisk_høy_test & prediksjon_høy_test).sum()
bommet_toppdag = (faktisk_høy_test & ~prediksjon_høy_test).sum()
falsk_alarm = (~faktisk_høy_test & prediksjon_høy_test).sum()
riktig_lav = (~faktisk_høy_test & ~prediksjon_høy_test).sum()

print(f"Dager over {grense} : {faktisk_høy_test.sum()}")
print(f"Treff: {treff}")
print(f"Falsk alarm: {falsk_alarm}") 
print(f"Bommet toppdag: {bommet_toppdag}")
print(f"Riktig lav: {riktig_lav}")

#Divide the days into low, moderate and high pollen levels.
klasse_faktisk = y_test.apply(pollenklasse)
klasse_prediksjon = pd.Series(test_prediksjoner).apply(pollenklasse)
print("Andel dager med riktig kategori:", (klasse_faktisk.to_numpy() == klasse_prediksjon.to_numpy()).mean())

#Confusion matrix
matrise = np.array([[treff, bommet_toppdag], 
                    [falsk_alarm, riktig_lav]])

visning = ConfusionMatrixDisplay(confusion_matrix=matrise, display_labels=["Høy", "Ikke høy"])
fig, ax = plt.subplots(figsize=(6, 5))
visning.plot(cmap="Blues", ax=ax)
plt.title(f"Lineær Regresjon, Gress, Test 2026 (grense: {grense})")
plt.xlabel("Modellens prediksjon")
plt.ylabel("Faktisk pollen")
plt.savefig("Confusion_matrix_linear_regression_gress.png", dpi=150, bbox_inches="tight")
plt.show()

#Plot
import matplotlib.pyplot as plt

plt.figure(figsize=(12, 5))
plt.plot(test["dato"], y_test, label="Faktisk pollen")
plt.plot(test["dato"], test_prediksjoner, label="Predikert pollen")
plt.xlabel("Dato")
plt.ylabel("Gresspollen")
plt.title("Pollenprediksjon: Gress")
plt.axhline(50, color='red', linestyle='--', label='Grense (50)')
plt.legend()
plt.tight_layout()
plt.savefig("Linear_regression_gress.png", dpi=150)
plt.show()

#Coefficients  
print("\n--- Koefissienter ---")
for navn, koeff in zip(features, final_modell.coef_):
    print(f"{navn}: {koeff: .3f}")
print(f"Konstantledd: {final_modell.intercept_: .3f}")

#Multiply the coefficients by the standard deviation of each feature som that the feauters can be compared to each other. 
viktighet = final_modell.coef_ * X_final.std()
viktighet = viktighet.abs().sort_values()
print(viktighet)