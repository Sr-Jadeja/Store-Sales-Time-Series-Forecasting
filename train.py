import torch
import torch.nn as nn
import numpy as np
import mlflow
import mlflow.pytorch
from torch.utils.data import DataLoader, TensorDataset

from model import TCNModel
from preprocess import load_and_pivot, scale_data, create_sequences

# ── Config ─────────────────────────────────────────────────────

EPOCHS     = 30
INPUT_LEN  = 120
OUTPUT_LEN = 16

# ── Setup ──────────────────────────────────────────────────────

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

df_pivot = load_and_pivot()
scaled, scaler = scale_data(df_pivot)

train_size = int(0.8 * len(scaled))
X_train, y_train = create_sequences(scaled[:train_size])
X_test,  y_test  = create_sequences(scaled[train_size:])

X_train_t = torch.FloatTensor(X_train).to(device)
y_train_t = torch.FloatTensor(y_train).to(device)
X_test_t  = torch.FloatTensor(X_test).to(device)
y_test_t  = torch.FloatTensor(y_test).to(device)

train_ds = TensorDataset(X_train_t, y_train_t)
criterion = nn.MSELoss()

# ── Hyperparameter Search ──────────────────────────────────────

mlflow.set_experiment("Store-Sales-Time-Series-Forecasting")

learning_rates = [0.001, 0.0005, 0.0001]
batch_sizes    = [16, 32]

print("\n--- Hyperparameter Search (6 runs) ---")
for lr in learning_rates:
    for batch in batch_sizes:
        run_name = f"TCN_LR-{lr}_Batch-{batch}"
        print(f"Starting: {run_name}")

        with mlflow.start_run(run_name=run_name):
            mlflow.log_params({"lr": lr, "batch_size": batch, "epochs": EPOCHS})

            model = TCNModel().to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            loader = DataLoader(train_ds, batch_size=batch, shuffle=True)

            for epoch in range(EPOCHS):
                model.train()
                epoch_loss = 0
                for xb, yb in loader:
                    optimizer.zero_grad()
                    loss = torch.sqrt(criterion(model(xb), yb))
                    loss.backward()
                    optimizer.step()
                    epoch_loss += loss.item()

                avg_loss = epoch_loss / len(loader)
                mlflow.log_metric("train_loss", avg_loss, step=epoch)

            mlflow.pytorch.log_model(model, "model")
            print(f"  Done | Final loss: {avg_loss:.4f}")

# ── Final Model (best config: lr=0.001, batch=16) ──────────────

print("\n--- Training Final Production Model ---")
full_scaled, _ = scale_data(df_pivot)
X_full, y_full = create_sequences(full_scaled)
full_ds = TensorDataset(
    torch.FloatTensor(X_full).to(device),
    torch.FloatTensor(y_full).to(device)
)

with mlflow.start_run(run_name="FINAL_PRODUCTION_MODEL"):
    mlflow.log_params({"lr": 0.001, "batch_size": 16, "epochs": EPOCHS, "stage": "production"})

    final_model = TCNModel().to(device)
    optimizer   = torch.optim.Adam(final_model.parameters(), lr=0.001)
    loader      = DataLoader(full_ds, batch_size=16, shuffle=True)

    for epoch in range(EPOCHS):
        final_model.train()
        epoch_loss = 0
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = torch.sqrt(criterion(final_model(xb), yb))
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(loader)
        mlflow.log_metric("final_train_loss", avg_loss, step=epoch)

    torch.save(final_model.state_dict(), "data/original.pth")
    mlflow.pytorch.log_model(final_model, "store_sales_production_model")
    print(f"Final model saved | Loss: {avg_loss:.4f}")
