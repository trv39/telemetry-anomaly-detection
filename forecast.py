import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA


def make_sequences(series, seq_len=30, horizon=1):
    X, y = [], []
    for i in range(len(series) - seq_len - horizon + 1):
        X.append(series[i:i + seq_len])
        y.append(series[i + seq_len:i + seq_len + horizon])
    return np.array(X), np.array(y)


class SequenceForecaster:
    def __init__(self, model_type="lstm", input_size=1, hidden_size=64, num_layers=2, seq_len=30, device=None):
        import torch
        import torch.nn as nn

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.seq_len = seq_len

        rnn_cls = nn.LSTM if model_type == "lstm" else nn.GRU

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.rnn = rnn_cls(input_size, hidden_size, num_layers, batch_first=True)
                self.fc = nn.Linear(hidden_size, 1)

            def forward(self, x):
                out, _ = self.rnn(x)
                return self.fc(out[:, -1, :])

        self.model = Net().to(self.device)

    def fit(self, series, epochs=20, batch_size=64, lr=1e-3, val_split=0.1):
        torch = self.torch
        X, y = make_sequences(series, self.seq_len)
        X = X.reshape(-1, self.seq_len, 1)
        n_val = int(len(X) * val_split)
        X_train, X_val = X[:-n_val], X[-n_val:]
        y_train, y_val = y[:-n_val], y[-n_val:]

        X_train_t = torch.tensor(X_train, dtype=torch.float32).to(self.device)
        y_train_t = torch.tensor(y_train, dtype=torch.float32).to(self.device)
        X_val_t = torch.tensor(X_val, dtype=torch.float32).to(self.device)
        y_val_t = torch.tensor(y_val, dtype=torch.float32).to(self.device)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        loss_fn = torch.nn.MSELoss()

        history = {"train_loss": [], "val_loss": []}
        n_batches = max(1, len(X_train_t) // batch_size)

        for epoch in range(epochs):
            self.model.train()
            perm = torch.randperm(len(X_train_t))
            epoch_loss = 0.0
            for b in range(n_batches):
                idx = perm[b * batch_size:(b + 1) * batch_size]
                xb, yb = X_train_t[idx], y_train_t[idx]
                optimizer.zero_grad()
                pred = self.model(xb)
                loss = loss_fn(pred, yb)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()

            self.model.eval()
            with torch.no_grad():
                val_pred = self.model(X_val_t)
                val_loss = loss_fn(val_pred, y_val_t).item()

            history["train_loss"].append(epoch_loss / n_batches)
            history["val_loss"].append(val_loss)

        return history

    def predict(self, series):
        torch = self.torch
        X, _ = make_sequences(series, self.seq_len)
        X = X.reshape(-1, self.seq_len, 1)
        X_t = torch.tensor(X, dtype=torch.float32).to(self.device)
        self.model.eval()
        with torch.no_grad():
            preds = self.model(X_t).cpu().numpy().flatten()
        return preds


def arima_forecast(series, order=(2, 1, 2), train_frac=0.8):
    n_train = int(len(series) * train_frac)
    train, test = series[:n_train], series[n_train:]
    model = ARIMA(train, order=order)
    fitted = model.fit()
    forecast = fitted.forecast(steps=len(test))
    return np.asarray(forecast), np.asarray(test)


def forecast_deviation_scores(actual, predicted):
    actual = np.asarray(actual).flatten()
    predicted = np.asarray(predicted).flatten()
    n = min(len(actual), len(predicted))
    residual = np.abs(actual[:n] - predicted[:n])
    threshold = residual.mean() + 3 * residual.std()
    flags = (residual > threshold).astype(int)
    return residual, flags, threshold
