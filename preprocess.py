import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler

INPUT_LEN  = 120   # days of history fed to model
OUTPUT_LEN = 16    # days to predict


def load_and_pivot(csv_path="data/train.csv"):
    """Load raw training CSV and pivot to wide format (date × store_family)"""
    df = pd.read_csv(csv_path, index_col="id")
    df = df.reset_index().drop(["onpromotion", "id"], axis=1)
    df["store_family"] = df["store_nbr"].astype(str) + "_" + df["family"]
    df_pivot = df.pivot(index="date", columns="store_family", values="sales")
    print(f"Pivoted shape: {df_pivot.shape}  ({df_pivot.shape[1]} series)")
    return df_pivot


def scale_data(df_pivot, scaler_path="data/scaler.pkl"):
    """Fit StandardScaler on full data and save it. Returns scaled array."""
    scaler = StandardScaler()
    scaled = scaler.fit_transform(df_pivot)
    joblib.dump(scaler, scaler_path)
    print(f"Scaler saved to {scaler_path}")
    return scaled, scaler


def create_sequences(data, input_len=INPUT_LEN, output_len=OUTPUT_LEN):
    """Create sliding-window (X, y) sequence pairs from scaled array"""
    X, y = [], []
    for i in range(len(data) - input_len - output_len + 1):
        X.append(data[i : i + input_len])
        y.append(data[i + input_len : i + input_len + output_len])
    return np.array(X), np.array(y)


if __name__ == "__main__":
    df_pivot = load_and_pivot()
    scaled, _ = scale_data(df_pivot)

    train_size = int(0.8 * len(scaled))
    X_train, y_train = create_sequences(scaled[:train_size])
    X_test,  y_test  = create_sequences(scaled[train_size:])

    print(f"X_train: {X_train.shape}  y_train: {y_train.shape}")
    print(f"X_test:  {X_test.shape}   y_test:  {y_test.shape}")
