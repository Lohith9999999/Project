import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv("data/processed/processed_data.csv")

X = df.drop("DRP_FLAG", axis=1)
y = df["DRP_FLAG"]

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2)

with mlflow.start_run():

    model = RandomForestClassifier()
    model.fit(X_train,y_train)

    preds = model.predict(X_test)

    acc = accuracy_score(y_test,preds)

    mlflow.log_metric("accuracy",acc)

    mlflow.sklearn.log_model(
        model,
        "drp_model",
        registered_model_name="DRP_Risk_Model"
    )