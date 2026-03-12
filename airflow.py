# from airflow import DAG
# from airflow.operators.python import PythonOperator
# from datetime import datetime
# from src.data_ingestion import ingest_data
# from src.feature_engineering import create_features
# from src.train_model import train_model


# with DAG(
#     dag_id="drp_model_pipeline",
#     start_date=datetime(2024,1,1),
#     schedule_interval="@daily",
#     catchup=False
# ) as dag:

#     ingest = PythonOperator(
#         task_id="ingest_data",
#         python_callable=ingest_data
#     )

#     feature = PythonOperator(
#         task_id="feature_engineering",
#         python_callable=create_features
#     )

#     train = PythonOperator(
#         task_id="train_model",
#         python_callable=train_model
#     )

#     ingest >> feature >> train