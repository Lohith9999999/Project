import pandas as pd
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset
import smtplib
from email.mime.text import MIMEText

reference_data = pd.read_csv("data/reference_data.csv")
current_data = pd.read_csv("prediction_logs.csv")

report=Report(metrics=[DataDriftPreset()])
report.run(
    reference_data=reference_data,
    current_data=current_data
)

report.save_html("monitoring/drift_report.html")

drift_detected = report.as_dict()["metrics"][0]["result"]["dataset_drift"]

print("Dataset Drift:", drift_detected)

def send_alert():
    sender="mlop@company.com"
    receiver="riskteam@company.com"

    msg=MIMEText("⚠️ DRP Model Drift Detected. Please retrain the model.")
    msg['subject']="Model Drift Alert"
    msg['From']=sender
    msg['To']=receiver

    server=smtplib.SMTP("smtp.gmail.com",587)
    server.starttls()
    server.login(sender,password="Your Password")
    server.sendmail(sender,receiver,msg.as_string())
    server.quit()


if drift_detected:
    print("Drift Detection Alert")

    send_alert()