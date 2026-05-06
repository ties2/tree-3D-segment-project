"""
Peren 2.0 — Airflow DAG (optional orchestration)

Runs the full training pipeline on a schedule or manual trigger.
"""

from datetime import datetime, timedelta

# Uncomment when using Airflow:
# from airflow import DAG
# from airflow.operators.bash import BashOperator

default_args = {
    "owner": "lucas",
    "depends_on_past": False,
    "start_date": datetime(2026, 2, 6),
    "retries": 1,
    "retry_delay": timedelta(minutes=10),
}

# dag = DAG(
#     "peren2_training_pipeline",
#     default_args=default_args,
#     schedule_interval=None,  # manual trigger
#     catchup=False,
# )
#
# ingest = BashOperator(task_id="ingest", bash_command="python -m src.data.ingest -c config/config.yaml", dag=dag)
# preprocess = BashOperator(task_id="preprocess", bash_command="python -m src.data.preprocess -c config/config.yaml", dag=dag)
# train_seg = BashOperator(task_id="train_seg", bash_command="python -m src.models.train -c config/config.yaml -t segmentation", dag=dag)
# evaluate = BashOperator(task_id="evaluate", bash_command="python -m src.models.evaluate -c config/config.yaml", dag=dag)
#
# ingest >> preprocess >> train_seg >> evaluate
