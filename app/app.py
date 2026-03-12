from flask import Flask,request,jsonify
import joblib
import pandas as pd
import pickle 
import os 
import mlflow

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "model.pkl")

model = joblib.load(MODEL_PATH)

app=Flask(__name__)
# model=joblib.load("/models/model.pkl")
# model = joblib.load("models/model.pkl")

# with open("models/model.pkl",'rb') as f:
#     model=pickle.load(f)
@app.route("/hello",methods=['GET'])
def hello():
    # ds={
    #     'a':10,
    #     "b":20
    # }
    # data=request.get_json(ds)
    # return data
    return "hello"
@app.route('/predict',methods=['POST'])
def predict():

    data = request.get_json()

    df = pd.DataFrame([data])

    
    with mlflow.start_run():
        pred = model.predict(df)[0]
        prob = model.predict_proba(df)[0][1]

        # prediction = model.predict(df)[0]

        mlflow.log_param("request_size", len(df))
        mlflow.log_metric("prediction_mean", pred.mean())\
    
    # return jsonify({"prediction": int(prediction[0])})

    return jsonify({
        "drp_flag": int(pred),
        "risk_probability": float(prob)
    })




if __name__=="__main__":
    app.run(debug=True)