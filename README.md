# Store Sales Time Series Forecasting

This project implements a Temporal Convolutional Network (TCN) to forecast retail sales for 1,782 different product-store combinations for the Corporación Favorita Kaggle competition. It features a complete MLOps pipeline including experiment tracking, data versioning, and model optimization.

---

## Key Features
- Architecture: Developed a multi-step Temporal Convolutional Network (TCN) in PyTorch, utilizing dilated convolutions to capture long-term dependencies in 5 years of sales data.

- Experiment Tracking: Used MLflow to conduct a hyperparameter grid search (Learning Rate, Batch Size), identifying the optimal configuration for convergence.

![](screenshots/Img1.png)
![](screenshots/Img2.png)

- Data Versioning: Implemented DVC (Data Version Control) to efficiently track and manage CSV datasets and model artifacts without increasing Git repository size.

- Inference Optimization: Applied Post-Training Quantization, reducing the model size by 61.6% (8.88MB → 3.41MB).

---

## Project Structure

```
Store-Sales-Time-Series-Forecasting/
├── model.py
├── preprocess.py
├── train.py
├── predict.py
├── requirements.txt
├── data/
│   ├── train.csv
│   └── test.csv
└── screenshots/
```

---

## Setup

```bash
pip install -r requirements.txt
```

Download `train.csv` and `test.csv` from [Kaggle](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data) and place them in `data/`.

---

## Run

```bash
# Step 1: Check data shape and scaler
python preprocess.py

# Step 2: Train (MLflow grid search + final model)
python train.py

# Step 3: Generate submission + quantize
python predict.py
```

MLflow experiment UI:
```bash
mlflow ui
```

---

## Model Details

- **Architecture:** TCN with dilated convolutions (dilation 1, 2, 4)
- **Input:** 120 days of history across 1,782 series
- **Output:** 16-day forecast for all series simultaneously
- **Loss:** RMSE
- **Quantization:** Dynamic INT8 (~61% size reduction)

---

## Tech Stack

Python, PyTorch, scikit-learn, MLflow, pandas, NumPy