import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error, ConfusionMatrixDisplay

#Baselinemodel for grass. If a model is not better than the baseline, it has not learned anything.
#The baseline guesses that todays pollen level is the same as yesterdays. 

#Load pollen and weather data
df = pd.read_csv("data/full_pollen_and_weather_data_Zurich.csv", sep=";")
df["master_timestamp"] = pd.to_datetime(df["master_timestamp"])
df["dato"] = df["master_timestamp"].dt.date

#Rename the colums to make it easier to understand what they represent.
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
daglig = df.groupby("dato").agg(
    gress_snitt=("gress", "mean"),
    gress_antall=("gress", "count"),
    temp_snitt=("temperatur", "mean"),
    temp_antall=("temperatur", "count"),
    luftfukt_snitt=("luftfuktighet", "mean"),
    luftfukt_antall=("luftfuktighet", "count"),
    solskinn_sum=("solskinn", "sum"),
    solskinn_antall=("solskinn", "count")
).reset_index()

daglig["dato"] = pd.to_datetime(daglig["dato"])

#Remove days with fewer that 20 valid hourly measurments for each feature. 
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

#Yesterday's pollen
daglig = daglig.sort_values("dato").reset_index(drop=True)
daglig["gress_i_går"] = daglig["gress_snitt"].shift(1)

#Feautures that will be used
features = ["temp_snitt", "luftfukt_snitt",  "solskinn_sum", "gress_i_går"]

#Target = todays pollen levels
target = "gress_snitt"

#Remove days where something is missing
daglig = daglig.dropna(subset=features + [target]).reset_index(drop=True)

#The grass season is from April to September. We want to predict pollen levels during this period, so we filter out the rest of the months.
gress_sesong = daglig[daglig["dato"].dt.month.between(4, 9)]

#Split into training, validation and test sets. We use 2023 and 2024 for training, 2025 for validation and 2026 for testing.
gress_sesong["år"] = gress_sesong["dato"].dt.year

trening = gress_sesong[gress_sesong["år"].isin([2023, 2024])]
validering = gress_sesong[gress_sesong["år"] == 2025]
test = gress_sesong[gress_sesong["år"] == 2026]

y_validering = validering[target]
y_test = test[target]

print(f"Trening: {len(trening)} dager , Validering: {len(validering)} dager , Test: {len(test)} dager")
print("Snitt pollen i valideringen:", y_validering.mean())

#The baseline guesses that today's pollen level is the same as yesterday's. This is a simple baseline we can compare out models against, to see whether the model actually gives better predictions than the baseline. 
validering_prediksjoner = validering["gress_i_går"]

print(f"\n--- Baseline (gjetter gårsdagen), validering (2025) ---")
print("MAE:", mean_absolute_error(y_validering, validering_prediksjoner))
print("R2:", r2_score(y_validering, validering_prediksjoner))
print("RMSE:", root_mean_squared_error(y_validering, validering_prediksjoner))

#Baseline for the test sett (2026)
test_prediksjoner = test["gress_i_går"]
test_prediksjoner = np.maximum(test_prediksjoner, 0)  #pollen kan ikke være negativ
print(f"\n--- Baseline (gjetter gårsdagen), test (2026) ---")
print("MAE:", mean_absolute_error(y_test, test_prediksjoner))
print("R2:", r2_score(y_test, test_prediksjoner))
print("RMSE:", root_mean_squared_error(y_test, test_prediksjoner))

#Confusion matrix for the baseline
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


matrise = np.array([[treff, bommet_toppdag], 
                    [falsk_alarm, riktig_lav]])

visning = ConfusionMatrixDisplay(confusion_matrix=matrise, display_labels=["Høy", "Ikke høy"])
fig, ax = plt.subplots(figsize=(6, 5))
visning.plot(cmap="Blues", ax=ax)
plt.title(f"Baseline, Gress, Test 2026 (grense: {grense})")
plt.xlabel("Baselinens prediksjon")
plt.ylabel("Faktisk pollen")
plt.savefig("Confusion_matrix_baseline_gress.png", dpi=150, bbox_inches="tight")
plt.show()