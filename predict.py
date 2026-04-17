import os
import torch
import numpy as np
import pandas as pd
import joblib

from model import TCNModel
from preprocess import load_and_pivot, scale_data

INPUT_LEN = 120

# ── Load artifacts ─────────────────────────────────────────────

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = TCNModel().to(device)
model.load_state_dict(torch.load("data/original.pth", map_location=device))
model.eval()

scaler = joblib.load("data/scaler.pkl")

# ── Prepare input sequence ─────────────────────────────────────

df_pivot = load_and_pivot()
full_scaled, _ = scale_data(df_pivot)

last_seq = torch.FloatTensor(full_scaled[-INPUT_LEN:]).unsqueeze(0).to(device)

# ── Inference ─────────────────────────────────────────────────

with torch.no_grad():
    preds = model(last_seq).cpu().numpy().squeeze(0)   # (16, num_series)

preds = scaler.inverse_transform(preds)
preds = np.maximum(preds, 0)   # clip negative sales to 0

# ── Build submission CSV ───────────────────────────────────────

test_df = pd.read_csv("data/test.csv")
test_df["store_family"] = test_df["store_nbr"].astype(str) + "_" + test_df["family"]
dates = sorted(test_df["date"].unique())

pred_df   = pd.DataFrame(preds, index=dates, columns=df_pivot.columns)
pred_long = pred_df.stack().reset_index()
pred_long.columns = ["date", "store_family", "sales"]

submission = test_df.merge(pred_long, on=["date", "store_family"], how="left")[["id", "sales"]]
submission.to_csv("submission.csv", index=False)
print(f"Submission saved: {submission.shape[0]} rows → submission.csv")

# ── Post-Training Quantization ─────────────────────────────────

quantized = torch.quantization.quantize_dynamic(
    model, {torch.nn.Linear, torch.nn.Conv1d}, dtype=torch.qint8
)
torch.save(quantized.state_dict(), "data/quantized.pth")

orig_mb = os.path.getsize("data/original.pth") / 1e6
quant_mb = os.path.getsize("data/quantized.pth") / 1e6
print(f"Original:  {orig_mb:.2f} MB")
print(f"Quantized: {quant_mb:.2f} MB  ({(1 - quant_mb/orig_mb)*100:.1f}% reduction)")
