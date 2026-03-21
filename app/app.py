# from flask import Flask,request,jsonify
# import joblib
# import pandas as pd
# import pickle 
# import os 
# import mlflow
# from datetime import datetime

# BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# MODEL_PATH = os.path.join(BASE_DIR, "models", "model.pkl")

# model = joblib.load(MODEL_PATH)

# app=Flask(__name__)
# # model=joblib.load("/models/model.pkl")
# # model = joblib.load("models/model.pkl")

# # with open("models/model.pkl",'rb') as f:
# #     model=pickle.load(f)
# @app.route("/hello",methods=['GET'])
# def hello():
#     return "hello"

# @app.route('/predict',methods=['POST'])
# def predict():

#     data = request.get_json()

#     df = pd.DataFrame([data])

    
#     with mlflow.start_run():
#         pred = model.predict(df)[0]
#         prob = model.predict_proba(df)[0][1]

#         # prediction = model.predict(df)[0]

#         mlflow.log_param("request_size", len(df))
#         mlflow.log_metric("prediction_mean", pred.mean())\
    
#     # return jsonify({"prediction": int(prediction[0])})

#     return jsonify({
#         "drp_flag": int(pred),
#         "risk_probability": float(prob)
#     })

# def log_prediction(data,pred):

#     log = pd.DataFrame({
#         "timestamp":[datetime.now()],
#         "prediction":[pred]
#     })

#     log.to_csv("prediction_logs.csv",mode="a",header=False,index=False)

# if __name__=="__main__":
#     app.run(debug=True)
from flask import Flask, request, jsonify
import pandas as pd
import mlflow.pyfunc
import os

# MODEL_URI = "file:///D:/Project/src/mlruns/1/models/m-1e7c481ba439487cbcf68de52efa9"

# MODEL_URI = "file:///D:/Project/src/mlruns/1/models/m-9925d168554f4952bf2908e0b28def7b/artifacts"
# mlflow.set_tracking_uri("file:./src/src/mlruns")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MLRUNS_PATH = os.path.join(BASE_DIR, "src", "mlruns")

mlflow.set_tracking_uri(f"file:{MLRUNS_PATH}")

MODEL_URI = "models:/DRP_Risk_Model/1"

# MODEL_URI = "models:/DRP_Risk_Model/0"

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