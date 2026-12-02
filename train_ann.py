"""
Feed-Forward ANN (5 -> 16 -> 8 -> 1) for 5-Minute Ahead PV Module Temperature Prediction.
Matches Table 1A & Section 4.2 of the manuscript.
"""

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset


class ThermalANN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(5, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1),  # Linear output
        )

    def forward(self, x):
        return self.net(x)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.clip(y_true, 1e-6, None))) * 100.0)
    r2 = float(r2_score(y_true, y_pred))
    return {"RMSE": rmse, "MAE": mae, "MAPE": mape, "R2": r2}


def train_ann_model(csv_path: str = "pv_30day_dataset.csv", seed: int = 42):
    torch.manual_seed(seed)
    np.random.seed(seed)

    df = pd.read_csv(csv_path)
    features = ["G_Wm2", "T_a_C", "V_w_ms", "RH_pct", "T_p_prev_C"]
    target = "T_p_C"

    X = df[features].values.astype(np.float32)
    y = df[target].values.astype(np.float32).reshape(-1, 1)

    # Chronological 70% / 15% / 15% split (3,024 / 648 / 648 samples)
    n_total = len(df)
    n_train = int(0.70 * n_total)
    n_val = int(0.15 * n_total)

    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train : n_train + n_val], y[n_train : n_train + n_val]
    X_test, y_test = X[n_train + n_val :], y[n_train + n_val :]

    # Min-Max normalization fit strictly on training data
    scaler = MinMaxScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train_s), torch.tensor(y_train)),
        batch_size=32,
        shuffle=True,
    )

    model = ThermalANN()
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)  # L2 reg

    best_val_loss = float("inf")
    patience, patience_counter = 20, 0
    best_state = None

    for epoch in range(1, 301):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_pred = model(torch.tensor(X_val_s))
            val_loss = criterion(val_pred, torch.tensor(y_val)).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping triggered at epoch {epoch}")
                break

    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        pred_train = model(torch.tensor(X_train_s)).numpy().flatten()
        pred_val = model(torch.tensor(X_val_s)).numpy().flatten()
        pred_test = model(torch.tensor(X_test_s)).numpy().flatten()

    print("\n--- ANN Temperature Prediction Performance (Table 1B) ---")
    for name, yt, yp in [
        ("Training (70%)", y_train.flatten(), pred_train),
        ("Validation (15%)", y_val.flatten(), pred_val),
        ("Testing (15%)", y_test.flatten(), pred_test),
    ]:
        m = compute_metrics(yt, yp)
        print(
            f"{name:17s} | Samples: {len(yt):4d} | "
            f"RMSE: {m['RMSE']:.2f} C | MAE: {m['MAE']:.2f} C | "
            f"MAPE: {m['MAPE']:.2f}% | R2: {m['R2']:.3f}"
        )

    torch.save(model.state_dict(), "thermal_ann.pt")
    joblib.dump(scaler, "ann_scaler.joblib")
    print("Saved model to thermal_ann.pt and scaler to ann_scaler.joblib")


if __name__ == "__main__":
    train_ann_model()