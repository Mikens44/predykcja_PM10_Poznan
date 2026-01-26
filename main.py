import csv
import pandas as pd
import matplotlib.pyplot as plt
import itertools
import time
from sklearn.preprocessing import MinMaxScaler
from datetime import datetime
from functions import *
import os
from pathlib import Path
import optuna
import logging
import sys
from sklearn.metrics import median_absolute_error

# konfigurujemy logger, czyli obiekt odpowiadający za rejestrowanie komunikatów
optuna_logger = logging.getLogger("optuna")
optuna_logger.handlers.clear()
handler = logging.StreamHandler(sys.stdout)
handler.setFormatter(logging.Formatter("*** %(message)s ***"))
optuna_logger.addHandler(handler)
optuna_logger.setLevel(logging.INFO)

# pobieramy aktualną datę i godzinę
timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

# tworzymy podfoldery na pliki wynikowe w katalogu bazowym
BASE_DIR = Path(__file__).resolve().parent

PHASE1_DIR = BASE_DIR / "phase1_results"
PHASE2_DIR = BASE_DIR / "phase2_results"
FI_DIR = BASE_DIR / "fi_results"
BESTMODEL_DIR = BASE_DIR / "best_models"
PLOTS_DIR = BASE_DIR / "plots"
LOSSPLOTS_DIR = BASE_DIR / "loss_plots"

# tworzymy katalogi, jeśli nie istnieją
for d in [PHASE1_DIR, PHASE2_DIR, FI_DIR, BESTMODEL_DIR, PLOTS_DIR, LOSSPLOTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# tworzymy pełne ścieżki do plików
PHASE1_CSV = PHASE1_DIR / f"phase1_results_{timestamp}.csv"
PHASE2_CSV = PHASE2_DIR / f"phase2_results_{timestamp}.csv"
FI_CSV = FI_DIR / f"feature_importance_{timestamp}.csv"
BESTMODEL_PTH = BESTMODEL_DIR / f"best_model_{timestamp}.pth"
ARCHIVE_CSV = "archive.csv"
PLOT_PNG = PLOTS_DIR / f"plot_{timestamp}.png"
LOSSPLOT_PNG = LOSSPLOTS_DIR / f"loss_plot_{timestamp}.png"

# wybieramy urządzenie, na którym będą wykonywane treningi
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# wypisujemy nagłówki w plikach wynikowych
with open(PHASE1_CSV, mode='w', newline='', encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["LP", "CECHY", "ŚREDNI MAE", "ODCH STD", "LICZBA POWTÓRZEŃ", "PU_DOLNY", "PU_GÓRNY", "SZEROKOŚĆ",
                     "STOSUNEK"])

with open(PHASE2_CSV, mode='w', newline='', encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(
        ["LP", "CECHY", "SEQ_LEN", "BATCH_SIZE", "LR", "HIDDEN_SIZE", "NUM_LAYERS", "DROPOUT", "ŚREDNI MAE",
         "ODCH STD", "LICZBA PRÓB", "PU_DOLNY", "PU_GÓRNY", "SZEROKOŚĆ", "STOSUNEK"])

# wczytujemy dane z pliku Excela
df = pd.read_excel("../Poznań.xlsx", sheet_name="Sheet1")
df = df.drop(columns=["ul. Spychalskiego", "ul. Szymanowskiego", "ul. Dąbrowskiego"])
df = df.sort_values("Date").dropna().reset_index(drop=True)

# nadajemy kolumnom prostsze nazwy
df = df.rename(columns={
    "Średnie PM10": "PM10",
    "Średnie dobowe zachmurzenie ogólne": "zachmurzenie",
    "Średnia dobowa temperatura": "temperatura",
    "Średnia dobowa prędkość wiatru": "prędkość wiatru",
    "Średnie dobowe ciśnienie pary wodnej": "ciśnienie - para wodna",
    "Średnia dobowa wilgotność względna": "wilgotność",
    "Średnie dobowe ciśnienie na poziomie stacji": "ciśnienie - stacja",
    "Średnie dobowe ciśnienie na poziomie morza": "ciśnienie - morze",
    "Suma opadu dzień": "opad - dzień",
    "Suma opadu noc": "opad - noc"
})

# tworzymy kolumny cech kalendarzowych
df["dzień tygodnia"] = df["Date"].dt.dayofweek
df["czy weekend"] = (df["dzień tygodnia"] >= 5).astype(int)
df["dzień roku"] = df["Date"].dt.dayofyear
df["sinus dnia"] = np.sin(2 * np.pi * df["dzień roku"] / 365)
df["sinus2"] = np.sin(2 * np.pi * df["dzień roku"] / 365 + np.pi / 6)
df["sinus3"] = np.sin(2 * np.pi * df["dzień roku"] / 365 + np.pi / 3)
df["cosinus dnia"] = np.cos(2 * np.pi * df["dzień roku"] / 365)

# normalizujemy dane
df_copy = df.drop(columns=["Date"])
features = df_copy.columns
scaler = MinMaxScaler(feature_range=(0, 1))
scaled = scaler.fit_transform(df_copy)
scaled_df = pd.DataFrame(scaled, columns=features)
scaled_df["Date"] = df["Date"].values

# określamy listę cech (oprócz samego PM10), które mają w przewidywanych dniach pozostać nieznane dla modelu
FEATURES_TO_MASK = []

# określamy kategorię każdej z cech, którą chcemy uwzględnić i tworzymy wszystkie możliwe zestawy cech
base_features = ["PM10", "czy weekend"]
weather_features = ["temperatura", "prędkość wiatru", "wilgotność", "ciśnienie - stacja"]
time_features = ["sinus dnia"]#, "sinus2", "sinus3", "cosinus dnia"]

lista_cech = []
for time_f in time_features:
    for r in range(len(weather_features) + 1):
        for comb in itertools.combinations(weather_features, r):
            lista_cech.append(base_features + [time_f] + list(comb))

print(f"Liczba zestawów cech: {len(lista_cech)}")

# określamy parametry kontrolujące proces poszukiwania najlepszego modelu
REPEATS = 20  # liczba powtórzeń dla każdego zestawu cech (faza 1) lub hiperparametrów (faza 2)
TOP_K = 1  # liczba najlepszych zestawów cech z fazy 1, które uwzględnimy w fazie 2
N_PARAMS = 20  # liczba zestawów hiperparametrów testowanych w fazie 2
ALPHA = 0.05  # poziom istotności, według którego będziemy obliczać przedziały ufności dla średniego MAE
MAX_EPOCHS = 100  # maksymalna liczba podania modelowi wszystkich sekwencji danych podczas treningu
STARTUP_TRIALS = 9  # liczba prób, które nie mogą zostać przerwane w fazie 2
WARMUP_STEPS = 4  # liczba powtórzeń, które muszą zostać wykonane w każdej próbie w fazie 2
PRUNE_INTERVAL = 5  # co ile powtórzeń będziemy sprawdzali, czy należy przerwać próbę w fazie 2


# definiujemy słownik hiperparametrów i ustawiamy wartości, które zostaną wykorzystane w fazie 1
DEFAULTS = {
    "SEQUENCE_LENGTH": 7,  # liczba dni poprzedzających, z których będziemy brać dane jako sekwencję wejściową
    "BATCH_SIZE": 32,  # liczba próbek w jednej partii (batchu) podczas uczenia
    "LR": 0.001,  # learning rate – współczynnik szybkości uczenia
    "HIDDEN_SIZE": 64,  # liczba neuronów w warstwach ukrytych sieci
    "NUM_LAYERS": 2,  # liczba warstw rekurencyjnych modelu
    "DROPOUT": 0.2,  # prawdopodobieństwo wyłączenia neuronu w trakcie lub po zakończeniu treningu
}

# określamy przestrzeń hiperparametrów dla fazy 2
PARAM_SPACE = {
    "SEQUENCE_LENGTH": {"type": "categorical", "values": [3, 5, 7, 14, 30]},
    "BATCH_SIZE": {"type": "categorical", "values": [16, 32, 64, 128]},
    "LR": {"type": "float", "low": 1e-4, "high": 1e-2, "log": True},
    "HIDDEN_SIZE": {"type": "int", "low": 32, "high": 128},
    "NUM_LAYERS": {"type": "int", "low": 1, "high": 3},
    "DROPOUT": {"type": "float", "low": 0.0, "high": 0.3},
}

phase1_results = []  # lista rezultatów fazy 1

sequence_cache = {}  # słownik, który będzie przechowywał część obiektów utworzonych dla danego zestawu cech

# rozpoczynamy pomiar czasu
start_total = time.time()
start_phase1 = time.time()

# rozpoczynamy pętlę przechodzącą przez wszystkie zestawy cech
for idx, cechy in enumerate(lista_cech):
    print(f"\n\n[FAZA 1] Testujemy zestaw {idx + 1}/{len(lista_cech)}: {cechy}")

    # tworzymy (lub wczytujemy) sekwencje i tensory z danymi
    X_train, y_train, X_val, y_val, X_test, y_test, X_train_tensor, y_train_tensor, X_val_tensor, y_val_tensor, \
        X_test_tensor, y_test_tensor = prepare_data(cechy, sequence_cache, DEFAULTS["SEQUENCE_LENGTH"], scaled_df,
                                                    FEATURES_TO_MASK, device)

    # inicjalizujemy listę wynikową
    maes = []

    # rozpoczynamy pętlę wykonującą określoną wcześniej liczbę powtórzeń
    for rep in range(REPEATS):
        print(f"\n  powtórzenie {rep + 1}/{REPEATS}:")

        # zwracamy przewidywane (i prawdziwe) wartości PM10 dla danych walidacyjnych poprzez trening i walidację modelu
        preds_rescaled, true_rescaled, _, _, _, _ = \
            train_and_validate(X_train_tensor, y_train_tensor, X_val_tensor, y_val_tensor, X_train, X_val, y_val,
                               DEFAULTS["BATCH_SIZE"], DEFAULTS["HIDDEN_SIZE"], DEFAULTS["NUM_LAYERS"],
                               DEFAULTS["DROPOUT"], DEFAULTS["LR"], MAX_EPOCHS, device, scaler)

        # obliczamy średni MAE
        mae_val = mean_absolute_error(true_rescaled, preds_rescaled)
        maes.append(mae_val)
        print(f"MAE: {mae_val:.3f}")

    # obliczamy statystyki ogólne (ze wszystkich przewidywanych dni)
    avg_mae, std_mae, ci_lower, ci_upper, width, ratio = calculate_statistics(maes, REPEATS, ALPHA)
    print(f"\n[WYNIKI] Zestaw {idx + 1}/{len(lista_cech)}: {cechy} -> ŚR. MAE: {avg_mae:.3f}  "
          f"ODCH. STD.: {std_mae:.3f}")

    # zapisujemy do pliku wynikowego statystyki
    with open(PHASE1_CSV, mode='a', newline='', encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([idx + 1, str(cechy), avg_mae, std_mae, REPEATS, ci_lower, ci_upper, width, ratio])

    phase1_results.append({"features": cechy, "avg_mae": avg_mae, "std_mae": std_mae})

end_phase1 = time.time()
print(f"\nFaza 1 zakończona w {(end_phase1 - start_phase1) / 60:.2f} minut.")

# wybieramy określoną wcześniej liczbę najlepszych zestawów cech z fazy 1
phase1_results_sorted = sorted(phase1_results, key=lambda x: x["avg_mae"])
top_k = phase1_results_sorted[:TOP_K]
print(f"\n===== Najlepsze {TOP_K} zestawów cech z fazy 1 =====")
for r in top_k:
    print(r["features"], r["avg_mae"], r["std_mae"])

# inicjalizujemy listy, wartości błędów i model
phase2_records = []
best_train_losses = []
best_val_losses = []
best_val_mae = np.inf
best_rep_mae = np.inf
model = None

start_phase2 = time.time()

# rozpoczynamy pętlę przechodzącą przez wszystkie z wybranych zestawów cech
for t_idx, top_entry in enumerate(top_k):
    cechy = top_entry["features"]
    print(f"\n[FAZA 2] Rozpoczynamy testowanie hiperparametrów dla zestawu {t_idx + 1}/{len(top_k)}: {cechy}")

    start_set = time.time()

    # inicjalizujemy pruner, czyli narzędzie służące do przerywania badania nieobiecujących zestawów hiperparametrów
    pruner = optuna.pruners.MedianPruner(n_startup_trials=STARTUP_TRIALS, n_warmup_steps=WARMUP_STEPS,
                                         interval_steps=PRUNE_INTERVAL)

    # poszukujemy najlepszego zestawu hiperparametrów przy pomocy modułu Optuna
    study = optuna.create_study(direction="minimize", pruner=pruner)
    study.optimize(
        lambda trial: objective(trial, cechy, scaled_df, sequence_cache, device, REPEATS, ALPHA, MAX_EPOCHS,
                                PARAM_SPACE, scaler, FEATURES_TO_MASK),
        n_trials=N_PARAMS
    )
    best_trial = study.best_trial
    print(f"\n=== Najlepsza próba Optuny dla zestawu cech {t_idx + 1}/{len(top_k)} ===")
    print("Średni MAE:", best_trial.value)
    print("Hiperparametry:", best_trial.params)

    # nadpisujemy najlepszy rezultat, model i hiperparametry, jeśli dotychczasowy najlepszy wynik został przebity
    if best_trial.value < best_val_mae:
        best_val_mae = best_trial.value
        best_train_losses = best_trial.user_attrs["train_losses"]
        best_val_losses = best_trial.user_attrs["val_losses"]
        best_rep_mae = best_trial.user_attrs["best_rep_mae"]
        model = best_trial.user_attrs["model"]
        print(f"Nowy najlepszy model zapisany! MAE = {best_trial.value:.4f}")
        torch.save({
            "model_state": model.state_dict(),
            "cechy": cechy,
            "params": best_trial.params,
        }, BESTMODEL_PTH)

    # zapisujemy rezultaty dla wszystkich zestawów hiperparametrów do pliku wynikowego dla fazy 2
    with open(PHASE2_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        for trial_idx, trial in enumerate(study.trials):
            attrs = trial.user_attrs
            writer.writerow([
                f"{t_idx + 1}.{trial_idx + 1}",
                str(cechy),
                trial.params["seq_len"],
                trial.params["batch_size"],
                trial.params["lr"],
                trial.params["hidden_size"],
                trial.params["num_layers"],
                trial.params["dropout"],
                trial.value,
                attrs.get("mae_std"),
                attrs.get("reps"),
                attrs.get("ci_lower"),
                attrs.get("ci_upper"),
                attrs.get("width"),
                attrs.get("ratio"),
            ])

            if trial_idx == 0:
                print("\n")

            print(
                f"  próba {trial_idx + 1}/{len(study.trials)} "
                f"-> seq_len={trial.params['seq_len']}, batch_size={trial.params['batch_size']}, "
                f"lr={trial.params['lr']}, hidden_size={trial.params['hidden_size']}, "
                f"num_layers={trial.params['num_layers']}, dropout={trial.params['dropout']} "
                f"-> MAE={trial.value:.3f} ± {attrs.get('width') / 2:.3f}"
            )

            phase2_records.append({
                "features": cechy,
                "seq_len": trial.params["seq_len"], "batch_size": trial.params["batch_size"],
                "lr": trial.params["lr"], "hidden_size": trial.params["hidden_size"],
                "num_layers": trial.params["num_layers"], "dropout": trial.params["dropout"], "mae": trial.value
            })

    end_set = time.time()
    print(f"\nDobór hiperparametrów dla zestawu {t_idx + 1}/{len(top_k)} zakończony"
          f" w {(end_set - start_set) / 60:.2f} minut.")
    print("\n")

end_phase2 = time.time()
print(f"\nFaza 2 zakończona w {(end_phase2 - start_phase2) / 60:.2f} minut.")

# rysujemy wykres strat treningowych i walidacyjnych dla najlepszej próby dla najlepszego modelu i hiperparametrów
plt.figure(figsize=(10, 4))
plt.plot(best_train_losses, label="Trening")
plt.plot(best_val_losses, label="Walidacja")
plt.title("Przebieg wartości funkcji straty (MSE) w kolejnych epokach uczenia")
plt.xlabel("Epoka")
plt.ylabel("MSE")
plt.legend()
plt.grid(True)
plt.savefig(LOSSPLOT_PNG)

# wczytujemy słownik najlepszego modelu z pliku
checkpoint = torch.load(BESTMODEL_PTH)
seq_len = checkpoint["params"]["seq_len"]
cechy = checkpoint["cechy"]

print("\n")
print("Wyniki dla najlepszego modelu:")
print(f"\nMAE (dla danych walidacyjnych) = {best_rep_mae:.4f}")

# tworzymy (lub wczytujemy) sekwencje i tensory z danymi
X_train, y_train, X_val, y_val, X_test, y_test, X_train_tensor, y_train_tensor, X_val_tensor, y_val_tensor, \
    X_test_tensor, y_test_tensor = prepare_data(cechy, sequence_cache, seq_len, scaled_df, FEATURES_TO_MASK, device)

# odtwarzamy najlepszy model
best_model = LSTMModel(
    input_size=X_train.shape[2],
    hidden_size=checkpoint["params"]["hidden_size"],
    num_layers=checkpoint["params"]["num_layers"],
    dropout=checkpoint["params"]["dropout"]
).to(device)
best_model.load_state_dict(checkpoint["model_state"])

# testujemy najlepszy model na danych testowych
best_model.eval()
with torch.no_grad():
    preds = best_model(X_test_tensor).cpu().numpy()
pm10_min = scaler.data_min_[0]
pm10_max = scaler.data_max_[0]
preds_rescaled = preds * (pm10_max - pm10_min) + pm10_min
true_rescaled = y_test * (pm10_max - pm10_min) + pm10_min

# dla danych testowych rysujemy wykres danych prawdziwych oraz wartości przewidywanych
last_year = df["Date"].iloc[-1].year

plt.figure(figsize=(14, 5))
plt.plot(true_rescaled, label="Prawdziwe PM10")
plt.plot(preds_rescaled, label="Przewidywane PM10", linestyle="--")
plt.legend()
plt.title(f"Porównanie wartości rzeczywistych i przewidywanych stężenia PM10 "
          f"w Poznaniu w latach {last_year - 1}–{last_year}")
plt.xlabel("Dni testowe")
plt.ylabel("Stężenie PM10 w powietrzu [µg/m³]")
plt.grid(True)
plt.savefig(PLOT_PNG)

# obliczamy wartość MAE po przetestowaniu modelu
base_mae = mean_absolute_error(true_rescaled, preds_rescaled)
print(f"\nMAE (dla danych testowych) = {base_mae:.4f}")

medae = median_absolute_error(true_rescaled, preds_rescaled)
print(f"\nMedAE (dla danych testowych) = {medae:.4f}\n")

# przygotowujemy obiekty potrzebne do sprawdzenia "feature importance"
df_subset = df[cechy].copy()
features = df_subset.columns
feature_names = list(features)
n_features = len(feature_names)
fi_results = []
X_test_np = X_test.copy()
n_samples = X_test_np.shape[0]

print("\nBadanie Feature Impotance: \n")

# rozpoczynamy pętlę przechodzącą przez wszystkie cechy zawarte w najlepszej kombinacji
for feat_idx in range(n_features):
    # permutujemy sekwencje danej cechy zachowując ich wewnętrzne sekwencje czasowe
    perm = np.random.permutation(n_samples)
    X_perm = X_test_np.copy()
    X_perm[:, :, feat_idx] = X_test_np[perm, :, feat_idx]
    X_perm_tensor = torch.tensor(X_perm, dtype=torch.float32).to(device)

    # na danych testowych testujemy model ze spermutowaną jedną cechą
    best_model.eval()
    with torch.no_grad():
        preds_perm = best_model(X_perm_tensor).cpu().numpy()

    # przeskalowujemy dane, obliczamy MAE i różnicę względem bazowego MAE
    pm10_min = scaler.data_min_[0]
    pm10_max = scaler.data_max_[0]
    preds_perm_rescaled = preds_perm * (pm10_max - pm10_min) + pm10_min
    mae_perm = mean_absolute_error(true_rescaled, preds_perm_rescaled)
    importance = mae_perm - base_mae
    fi_results.append((feature_names[feat_idx], importance))
    print(f"Permutujemy dane dla cechy {feature_names[feat_idx]} -> MAE {mae_perm:.4f} (wzrost o {importance:.4f})")

# zapisujemy wyniki do pliku wynikowego
fi_results_sorted = sorted(fi_results, key=lambda x: -abs(x[1]))
with open(FI_CSV, mode='w', newline='', encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["Cecha", "Istotność (wzrost MAE)"])
    for name, imp in fi_results_sorted:
        writer.writerow([name, imp])

# kończymy pomiar czasu
end_total = time.time()
print(f"\nCały pipeline zakończony w {(end_total - start_total) / 60:.2f} minut.")

# otwieramy archiwum i zapisujemy do niego najważniejsze informacje
plik_istnieje = os.path.isfile(ARCHIVE_CSV)
filename = os.path.basename(__file__)

with open(ARCHIVE_CSV, mode="a", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    if not plik_istnieje:
        writer.writerow(["HORYZONT PRZEWIDYWAŃ", "LICZBA POWTÓRZEŃ", "LICZBA ZESTAWÓW CECH PRZECHODZĄCYCH DO FAZY 2",
                         "LICZBA_BADANYCH ZESTAWÓW HIPERPARAMETRÓW", "CZAS", "PLIK",
                         "NAJLEPSZY ŚREDNI WYNIK (MAE) DLA WALIDACJI", "NAJLEPSZY POJEDYNCZY WYNIK (MAE) DLA WALIDACJI",
                         "WYNIK (MAE) DLA TESTU"])
    writer.writerow([REPEATS, TOP_K, N_PARAMS, (end_total - start_total) / 60, filename, best_val_mae, best_rep_mae,
                     base_mae])
