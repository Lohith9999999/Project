
import mlflow
import mlflow.sklearn
import pandas as pd
import joblib
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# load dataset
# df = pd.read_csv("../data/processed/processed_data.csv")

import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

data_path = os.path.join(BASE_DIR, "data", "processed", "processed_data.csv")

df = pd.read_csv(data_path)

final_features = [
'MAX_DPD','AVG_DPD','MISSED_EMI_COUNT','MAX_MISSED_STREAK',
'LOAN_AMOUNT','EMI_AMOUNT','INTEREST_RATE','TENOR_MONTHS',
'EMI_to_income_ratio','TOTAL_PAYMENT','NUM_TRANSACTIONS',
'LOG_LOAN_AMOUNT','LOG_MAX_DPD','LOG_OUTSTANDING'
]

X = df[final_features]
y = df["DRP_flag"]

model = RandomForestClassifier()

import os
import mlflow

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MLRUNS_PATH = os.path.join(BASE_DIR, "src", "mlruns")

mlflow.set_tracking_uri(f"file:{MLRUNS_PATH}")

# mlflow.set_tracking_uri("file:./src/mlruns")


mlflow.set_experiment("DRP_Model")

with mlflow.start_run():

    model.fit(X, y)

    preds = model.predict(X)

    acc = accuracy_score(y, preds)

    mlflow.log_metric("accuracy", acc)

    mlflow.sklearn.log_model(
        model,
        artifact_path="model",
        registered_model_name="DRP_Risk_Model"
    )
