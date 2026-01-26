import torch.nn as nn


# definiujemy model i jego warstwy
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)  # warstwa(y) przetwarzająca dane
        self.dropout = nn.Dropout(dropout)  # warstwa dropout, wyłączająca część neuronów
        self.linear = nn.Linear(hidden_size, 1)  # warstwa zwracająca przewidywane wartości

    # definiujemy metodę sterującą przepływem danych i informacji przez model
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        out = lstm_out[:, -1]  # ostatni krok czasowy
        out = self.dropout(out)
        out = self.linear(out)
        return out
