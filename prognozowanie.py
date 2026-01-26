import torch
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from LSTMModel import LSTMModel


# === 1️⃣ Wczytanie zapisanego modelu i parametrów ===
checkpoint = torch.load("prognozowanie/model.pth", map_location=torch.device("cpu"))

model_state = checkpoint["model_state"]
cechy = checkpoint["cechy"]
params = checkpoint["params"]

PREDICT_HORIZON = 1

# === 2️⃣ Odzyskanie modelu ===
model = LSTMModel(
    input_size=len(cechy),
    predict_horizon=PREDICT_HORIZON,
    hidden_size=params["hidden_size"],
    num_layers=params["num_layers"],
    dropout=params["dropout"],
)

model.load_state_dict(model_state)
model.eval()  # tryb ewaluacji — wyłącza dropout itd.

pm10_min, pm10_max = 3.1, 207.37
wind_speed_min, wind_speed_max = 0, 12.9
temperature_min, temperature_max = -13.6, 30
humidity_min, humidity_max = 32.6, 100
pressure_min, pressure_max = 966.3, 1033.8
sine_min, sine_max = -1, 1

scaler = MinMaxScaler(feature_range=(0, 1))
X_min = [pm10_min, wind_speed_min, temperature_min, humidity_min, pressure_min, sine_min]
X_max = [pm10_max, wind_speed_max, temperature_max, humidity_max, pressure_max, sine_max]

# Dopasowanie scaler-a na podstawie zakresów
scaler.fit(pd.DataFrame([X_min, X_max], columns=[
    "PM10", "prędkość wiatru", "temperatura", "wilgotność", "ciśnienie - stacja", "sinus dnia"
]))

# === 3️⃣ Przygotowanie danych do prognozy ===
df = pd.read_excel("dane_do_prognoz.xlsx", sheet_name='Dane - sposób 1')
df = df.drop(columns=["prędkość wiatru [km/h]", "ciśnienie - morze"])
df = df.rename(columns={
    "Średnie PM10": "PM10",
    "Średnia dobowa prędkość wiatru": "prędkość wiatru",
    "Średnia dobowa temperatura": "temperatura",
    "Średnia dobowa wilgotność względna": "wilgotność",
    "Średnie dobowe ciśnienie na poziomie stacji": "ciśnienie - stacja"
})
df["Date"] = pd.to_datetime(df["Date"], format="%Y-%m-%d")
df["dzień tygodnia"] = df["Date"].dt.dayofweek
df["czy weekend"] = (df["dzień tygodnia"] >= 5).astype(int)
df["dzień roku"] = df["Date"].dt.dayofyear
df["sinus dnia"] = np.sin(2 * np.pi * df["dzień roku"] / 365)
df_copy = df.drop(columns=["dzień tygodnia", "dzień roku", "Date", "czy weekend"])
features = df_copy.columns
scaled = scaler.transform(df_copy)
scaled_data = pd.DataFrame(scaled, columns=features)
scaled_data["Date"] = df["Date"].values
scaled_data["czy weekend"] = df["czy weekend"].values

# przekształcenie danych w tensor sekwencji
X_input = torch.tensor(scaled_data[cechy].values, dtype=torch.float32).unsqueeze(0)
print(X_input.shape)

# === 4️⃣ Prognozowanie ===
num_days = scaled_data.shape[0] - params["seq_len"]
print(num_days)

preds = []
for i in range(num_days):
    data = X_input[:, i:i+params["seq_len"]+PREDICT_HORIZON, :]
    with torch.no_grad():
        pred = model(data)
    X_input[0, i+params["seq_len"], 0] = pred.item()
    preds.append(pred.item())

# === 5️⃣ Odskalowanie (jeśli chcesz mieć wartości rzeczywiste)
preds_rescaled = np.array(preds) * (pm10_max - pm10_min) + pm10_min

print(preds_rescaled)
