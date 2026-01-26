import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader
from LSTMModel import LSTMModel
import torch.nn as nn
from scipy import stats
from optuna.exceptions import TrialPruned
from sklearn.metrics import mean_absolute_error


# definiujemy metodę tworzącą sekwencje z danych
def create_sequences(df_seq, seq_length, pm10_col, features_to_mask):
    # rozdzielamy dane dla PM10 i pozostałych kolumn
    pm10_data = df_seq[pm10_col].values
    other_cols = [col for col in df_seq.columns if col != pm10_col]
    other_data = df_seq[other_cols].values

    # inicjalizujemy sekwencje
    xs = []
    ys = []

    # tworzymy listy długości 30
    for p in range(len(df_seq) - seq_length):
        # okno seq_length+1: dni 0..seq_length
        pm10_window = pm10_data[p:p + seq_length + 1]
        other_window = other_data[p:p + seq_length + 1]

        # tworzymy rzędy sekwencji
        seq_rows = []
        for r in range(seq_length + 1):
            if r < seq_length:
                # rzędy dla dni poprzedzających dni przewidywane wypełniamy wszystkimi danymi
                row = np.concatenate([[pm10_window[r]], other_window[r]])
            else:
                # rzędy przewidywanych dni wypełniamy 0.0 dla kolumny PM10 i maskowanych cech, resztę danymi
                masked = []
                for s, col in enumerate(other_cols):
                    if col in features_to_mask:
                        masked.append(0.0)
                    else:
                        masked.append(other_window[r][s])
                row = np.concatenate([[0.0], np.array(masked)])
            seq_rows.append(row)

        # dodajemy sekwencje do zbioru
        xs.append(np.array(seq_rows))
        ys.append(pm10_data[p + seq_length: p + seq_length + 1])  # rzeczywiste PM10 w przewidywane dni

    return np.array(xs), np.array(ys)


# definiujemy metodę przygotowującą tensory do treningu, walidacji i testowania
def prepare_data(dane, cache, seq_len, scaled_df, features_to_mask, device):
    key = tuple(dane + [str(seq_len)])
    if key in cache:
        # jeżeli dla danego zestawu cech były już utworzone obiekty, wczytujemy je
        X_train, y_train, X_val, y_val, X_test, y_test, X_train_tensor, y_train_tensor, X_val_tensor, y_val_tensor, \
            X_test_tensor, y_test_tensor = cache[key]
    else:
        # jeżeli jeszcze nie utworzono obiektów, wywołujemy metodę tworzącą sekwencje
        X_all, y_all = create_sequences(scaled_df[dane], seq_len, 'PM10', features_to_mask)

        # dzielimy dane na treningowe, walidacyjne i testowe
        X_train, X_test, y_train, y_test = train_test_split(X_all, y_all, shuffle=False, test_size=0.2)
        X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, shuffle=False, test_size=0.25)

        # konwertujemy sekwencje na tensory
        X_train_tensor = torch.tensor(X_train, dtype=torch.float32).to(device)
        y_train_tensor = torch.tensor(y_train, dtype=torch.float32).to(device)
        X_val_tensor = torch.tensor(X_val, dtype=torch.float32).to(device)
        y_val_tensor = torch.tensor(y_val, dtype=torch.float32).to(device)
        X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)
        y_test_tensor = torch.tensor(y_test, dtype=torch.float32).to(device)
        cache[key] = (X_train, y_train, X_val, y_val, X_test, y_test, X_train_tensor, y_train_tensor, X_val_tensor,
                      y_val_tensor, X_test_tensor, y_test_tensor)

    return X_train, y_train, X_val, y_val, X_test, y_test, X_train_tensor, y_train_tensor, X_val_tensor, y_val_tensor, \
        X_test_tensor, y_test_tensor


# definiujemy metodę służą do treningu i walidacji modelu
def train_and_validate(X_train_tensor, y_train_tensor, X_val_tensor, y_val_tensor, X_train, X_val, y_val, bs, hs, nl,
                       dr, lr, max_epochs, device, scaler):
    # powołujemy DataLoader, narzędzie służące do podawania sekwencji danych w partiach
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=bs, shuffle=True)

    # inicjalizujemy model
    model = LSTMModel(input_size=X_train.shape[2], hidden_size=hs, num_layers=nl,
                      dropout=dr).to(device)

    # definiujemy funkcję straty i optymalizator
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # inicjalizujemy parametry i obiekty przydatne podczas treningu i walidacji
    best_val_loss = float("inf")
    best_model_state = None
    epochs_no_improve = 0
    patience = 10
    train_losses = []
    val_losses = []

    # rozpoczynamy trening i przechodzimy w każdej epoce przez wszystkie partie danych
    for epoch in range(max_epochs):
        model.train()
        train_loss = 0.0

        # dla każdej partii danych wykonujemy wszystkie etapy treningu
        for xb, yb in train_loader:
            optimizer.zero_grad()  # wyzerowanie gradientów
            out = model(xb)  # przepływ danych przez wszystkie warstwy modelu
            loss = loss_fn(out, yb)  # błąd pomiędzy przewidzianymi a prawdziwymi wartościami
            loss.backward()  # zastosowanie algorytmu propagacji wstecznej
            optimizer.step()  # zatosowanie optymalizatora
            train_loss += loss.item()  # obliczamy błąd treningu

        # obliczamy średni błąd treningu ze wszystkich partii
        avg_train_loss = train_loss / len(train_loader)

        # przełączamy model w tryb ewaluacji, aby dokonać walidacji
        model.eval()
        with torch.no_grad():
            # obliczamy przewidywane wartości dla danych walidacyjnych oraz błąd walidacji
            preds = model(X_val_tensor)
            val_loss = loss_fn(preds, y_val_tensor)

        train_losses.append(avg_train_loss)
        val_losses.append(val_loss.item())

        # jeżeli błąd walidacji jest mniejszy niż poprzedni najlepszy, aktualizujemy model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict()
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        # jeżeli nie zanotowano poprawy od określonej liczby epok, przerywamy trening
        if epochs_no_improve >= patience:
            print(f"Przerywamy trening w epoce {epoch + 1}. Najmniejsza wartość błędu walidacji: {best_val_loss:.4f},"
                  f" otrzymano ją w epoce {epoch - patience + 1}.")
            break

    # wczytujemy wagi najlepszego modelu
    model.load_state_dict(best_model_state)

    # ponownie obliczamy przewidywane wartości PM10 dla tego modelu i zwracamy je razem z prawdziwymi
    with torch.no_grad():
        preds = model(X_val_tensor).cpu().numpy()

    pm10_min = scaler.data_min_[0]
    pm10_max = scaler.data_max_[0]
    preds_rescaled = preds * (pm10_max - pm10_min) + pm10_min
    true_rescaled = y_val * (pm10_max - pm10_min) + pm10_min

    return preds_rescaled, true_rescaled, model, X_val, train_losses, val_losses


# definiujemy metodę obliczającą statystyki
def calculate_statistics(lista, n, alpha):
    avg_mae = float(str(np.mean(lista)))
    std_mae = float(str(np.std(lista, ddof=1)))
    t_crit = stats.t.ppf(1 - alpha / 2, df=n - 1)
    margin = t_crit * std_mae / np.sqrt(n)
    width = 2 * margin
    ci_lower = avg_mae - margin
    ci_upper = avg_mae + margin
    ratio = width / avg_mae
    return avg_mae, std_mae, ci_lower, ci_upper, width, ratio


# definiujemy metodę, która podaje zestawy hiperparametrów do wypróbowania
def suggest_from_space(trial, name, space):
    if space["type"] == "categorical":
        return trial.suggest_categorical(name, space["values"])
    elif space["type"] == "int":
        return trial.suggest_int(name, space["low"], space["high"])
    elif space["type"] == "float":
        return trial.suggest_float(name, space["low"], space["high"], log=space.get("log", False))


# definiujemy metodę, która steruje przebiegiem prób w fazie 2
def objective(trial, cechy, df, sequence_cache, device, repeats, alpha, max_epochs, param_space,
              scaler, features_to_mask):
    # określamy hiperparametry
    seq_len = suggest_from_space(trial, "seq_len", param_space["SEQUENCE_LENGTH"])
    batch_size = suggest_from_space(trial, "batch_size", param_space["BATCH_SIZE"])
    lr = suggest_from_space(trial, "lr", param_space["LR"])
    hidden_size = suggest_from_space(trial, "hidden_size", param_space["HIDDEN_SIZE"])
    num_layers = suggest_from_space(trial, "num_layers", param_space["NUM_LAYERS"])
    dropout = suggest_from_space(trial, "dropout", param_space["DROPOUT"])

    # przygotowujemy dane
    X_train, y_train, X_val, y_val, X_test, y_test, X_train_tensor, y_train_tensor, X_val_tensor, y_val_tensor, \
        X_test_tensor, y_test_tensor = prepare_data(cechy, sequence_cache, seq_len, df,
                                                    features_to_mask, device)

    # inicjalizujemy inne obiekty
    maes = []
    best_rep_mae = np.inf
    best_rep_train_losses = []
    best_rep_val_losses = []
    best_rep_model = None

    # rozpoczynamy pętlę wykonującą określoną wcześniej liczbę powtórzeń
    for rep in range(repeats):
        if rep == 0:
            print("\n")
        else:
            print()
        print(f"  powtórzenie {rep + 1}/{repeats}:")

        # zwracamy przewidywane (i prawdziwe) wartości PM10 dla danych walidacyjnych poprzez trening i walidację modelu
        preds_rescaled, true_rescaled, model, _, train_losses, val_losses \
            = train_and_validate(X_train_tensor, y_train_tensor, X_val_tensor, y_val_tensor, X_train, X_val, y_val,
                                 batch_size, hidden_size, num_layers, dropout, lr, max_epochs, device,
                                 scaler)

        # obliczamy średni MAE dla każdego horyzontu (tj. jeden dzień wprzód, dwa dni wprzód, itd.)
        rep_maes = []
        mae_val = mean_absolute_error(true_rescaled, preds_rescaled)
        maes.append(mae_val)
        rep_maes.append(mae_val)

        print(f"MAE: {mae_val:.3f}")
        # obliczamy średnie MAE obecnego powtórzenia oraz wszystkich dotychczasowych i czasami zgłaszamy jedno z nich
        rep_avg_mae = np.mean(rep_maes)

        if rep >= 9:
            mae_so_far = np.mean(maes)
            trial.report(mae_so_far, step=rep)

        # jeżeli spełniony został warunek prunera, przerywamy próbę, obliczamy statystyki i określamy atrybuty
        if trial.should_prune():
            mae_mean, mae_std, ci_lower, ci_upper, width, ratio = calculate_statistics(maes, repeats, alpha)
            print(f"\n[OGÓLNE WYNIKI] Zestaw: {cechy} -> AVG MAE: {mae_mean:.3f}  STD: {mae_std:.3f}")
            print(f"Przerwano po powtórzeniu {rep + 1}/{repeats}")
            trial.set_user_attr("mae_std", mae_std)
            trial.set_user_attr("reps", rep + 1)
            trial.set_user_attr("ci_lower", ci_lower)
            trial.set_user_attr("ci_upper", ci_upper)
            trial.set_user_attr("width", width)
            trial.set_user_attr("ratio", ratio)
            trial.set_user_attr("train_losses", best_rep_train_losses)
            trial.set_user_attr("val_losses", best_rep_val_losses)
            trial.set_user_attr("model", best_rep_model)
            raise TrialPruned()

        # jeżeli średnie MAE z obecnego powtórzenia jest mniejsze niż dotychczasowe najlepsze, dokonujemy aktualizacji
        if rep_avg_mae < best_rep_mae:
            best_rep_mae = rep_avg_mae
            best_rep_train_losses = train_losses
            best_rep_val_losses = val_losses
            best_rep_model = model

    # obliczamy statystyki ogólne (ze wszystkich przewidywanych dni)
    mae_mean, mae_std, ci_lower, ci_upper, width, ratio = calculate_statistics(maes, repeats, alpha)
    print(f"\n[OGÓLNE WYNIKI] Zestaw: {cechy} -> AVG MAE: {mae_mean:.3f}  STD: {mae_std:.3f}")
    print("Wykonano wszystkie powtórzenia")

    # określamy atrybuty próby
    trial.set_user_attr("mae_std", mae_std)
    trial.set_user_attr("reps", repeats)
    trial.set_user_attr("ci_lower", ci_lower)
    trial.set_user_attr("ci_upper", ci_upper)
    trial.set_user_attr("width", width)
    trial.set_user_attr("ratio", ratio)
    trial.set_user_attr("train_losses", best_rep_train_losses)
    trial.set_user_attr("val_losses", best_rep_val_losses)
    trial.set_user_attr("model", best_rep_model)
    trial.set_user_attr("best_rep_mae", best_rep_mae)

    # zwracamy wartość optymalizowaną (im mniejsza, tym lepsza)
    return mae_mean
