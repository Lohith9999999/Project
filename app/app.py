
from flask import Flask, request, jsonify
import pandas as pd
import mlflow.pyfunc
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MLRUNS_PATH = os.path.join(BASE_DIR, "src", "mlruns")

mlflow.set_tracking_uri(f"file:{MLRUNS_PATH}")

MODEL_URI = "models:/DRP_Risk_Model/1"

model = mlflow.pyfunc.load_model(MODEL_URI)

app = Flask(__name__)

@app.route("/predict", methods=["POST"])
def predict():

    data = request.json
    df = pd.DataFrame([data])

    prediction = model.predict(df)[0]

    return jsonify({"prediction": int(prediction)})

if __name__ == "__main__":
    app.run(port=8000)