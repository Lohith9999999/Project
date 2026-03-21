
from flask import Flask, request, jsonify
import pandas as pd
import mlflow.pyfunc
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MLRUNS_PATH = os.path.join(BASE_DIR, "src", "mlruns")

mlflow.set_tracking_uri(f"file:{MLRUNS_PATH}")

MODEL_URI = "models:/DRP_Risk_Model/1"

# model = mlflow.pyfunc.load_model(MODEL_URI)
model = None

def load_model():
    global model
    if model is None:
        model = mlflow.pyfunc.load_model(MODEL_URI)
    return model

app = Flask(__name__)

@app.route("/predict", methods=["POST"])
def predict():

    data = request.json
    df = pd.DataFrame([data])
    loaded_model = load_model()  

    prediction = loaded_model.predict(df)[0]

    return jsonify({"prediction": int(prediction)})

if __name__ == "__main__":
    app.run(port=8000)