# PM10 Forecasting in Poznań

This project uses a long short-term memory (LSTM) network implemented in PyTorch to forecast mean daily PM10 concentrations in Poznań, Poland. The model predicts the next day's concentration from recent PM10 measurements and selected weather and calendar features, including available features for the forecast day.

## Results

### Test-set plot (2022–2023)

The blue solid line shows measured daily PM10 concentrations, and the orange dashed line shows the model's predictions. The horizontal axis indexes test days. Concentrations are in µg/m³.

<img width="847" height="458" alt="download" src="https://github.com/user-attachments/assets/bf5e3710-906e-41bf-933f-6a51d0639a8b" />

### Test-set metrics (2022–2023)

| Metric | Test-set result |
| --- | ---: |
| Mean absolute error (MAE) | 5.2583 µg/m³ |
| Median absolute error (MedAE) | 3.5223 µg/m³ |
| Mean absolute percentage error (MAPE) | 26.3393% |

### Forecasting strategy comparison (12–14 November 2025)

- **Method 1 (daily one-day-ahead forecasts)** produces a separate forecast for each successive day.
- **Method 2 (single three-day forecast)** produces forecasts for all three days in one run from the same starting point.

AE is the absolute error between the forecast and the measured concentration. APE is that error as a percentage of the measured concentration.

| Date | Measured (µg/m³) | Method 1 forecast (µg/m³) | Method 1 AE (µg/m³) | Method 1 APE (%) | Method 2 forecast (µg/m³) | Method 2 AE (µg/m³) | Method 2 APE (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2025-11-12 | 29.04 | 24.20 | 4.84 | 16.66 | 24.20 | 4.84 | 16.66 |
| 2025-11-13 | 20.79 | 23.76 | 2.97 | 14.26 | 23.98 | 3.19 | 15.32 |
| 2025-11-14 | 26.88 | 34.66 | 7.79 | 28.96 | 35.89 | 9.01 | 33.51 |
| **Mean error** | | | **5.20** | **19.96** | | **5.68** | **21.83** |

In this three-day comparison, the daily one-day-ahead forecasts had a lower MAE (5.20 vs. 5.68 µg/m³) and a lower MAPE (19.96% vs. 21.83%).

## Historical data

The following charts use 3,652 daily measurements from 2014–2023, stored in the `Średnie PM10` column of `Sheet1` in `Poznań.xlsx`.

<img width="1500" height="532" alt="download" src="https://github.com/user-attachments/assets/8b38a66e-c4d8-467b-9aab-f3a85a69a2c9" />

Each bar in the second chart shows the mean of all daily measurements for that calendar month across the ten years.

<img width="1500" height="532" alt="download" src="https://github.com/user-attachments/assets/14739511-a480-4063-8588-6e249da4ed59" />

## Setup

Run these commands in PowerShell from the project directory. The forecasting script was tested with Python 3.9.13.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch pandas numpy scikit-learn scipy matplotlib optuna openpyxl
```

## Forecast with the saved model

```powershell
.\.venv\Scripts\python.exe .\prognozowanie.py
```

The script loads `model.pth` and reads the `Dane - sposób 1` sheet in `dane_do_prognoz.xlsx`. It runs on CPU and prints forecasts in µg/m³ in worksheet order. It uses the first `seq_len` rows as input history, then feeds each predicted concentration back into the input window for subsequent predictions.

## Train and evaluate the model

```powershell
.\.venv\Scripts\python.exe .\main.py
```

The script reads `Sheet1` from `Poznań.xlsx`, sorts observations by date, drops incomplete rows, and creates calendar features. It splits the prepared sequences chronologically into training, validation, and test sets with an approximate 60/20/20 ratio. The script fits the `MinMaxScaler` before splitting, so the scaling ranges incorporate values from the validation and test periods.

1. The script compares 16 feature sets by validation MAE. Every set includes PM10, a weekend indicator, and an annual seasonality feature. The sets differ in their use of temperature, wind speed, humidity, and station-level pressure.
2. Optuna tunes the hyperparameters for the best feature set. The default configuration uses 20 repetitions per feature set or completed Optuna trial and up to 100 epochs per run. Training uses CUDA when available and CPU otherwise.
3. On the test set, the script plots the forecasts against the measurements, reports MAE and MedAE, and measures the change in MAE after permuting each input feature. The MAPE in the results table comes from the recorded evaluation.

`LSTMModel.py` defines the network. `functions.py` handles sequence preparation, training, validation, and Optuna trials.

To use a newly trained checkpoint for forecasting, update the checkpoint path, input preparation, and scaling ranges in `prognozowanie.py` to match that training run.

### Training outputs

| Path | Contents |
| --- | --- |
| `phase1_results/` | Feature set comparison results in CSV format |
| `phase2_results/` | Optuna trial results in CSV format |
| `best_models/` | Model weights, selected features, and hyperparameters in checkpoint files |
| `fi_results/` | Change in test MAE after permuting each feature, in CSV format |
| `plots/` | Test-set forecasts plotted against measurements |
| `loss_plots/` | Training and validation MSE curves |
| `archive.csv` | Summary updated after each run |




