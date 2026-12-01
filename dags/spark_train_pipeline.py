from datetime import datetime, timedelta

from airflow.decorators import dag
from airflow.models.param import Param
from airflow.operators.bash import BashOperator

JOBS = "/opt/airflow/jobs"


@dag(
    dag_id="spark_train_pipeline",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    params={
        "dataset": Param("covtype", enum=["covtype", "synthetic"]),
        "rows": Param(200000, type="integer", minimum=1000),
        "master": Param("local[2]", type="string"),
        "max_iter": Param(30, type="integer", minimum=1),
        "reg_param": Param(0.0, type="number", minimum=0),
        "price_per_node_hour": Param(0.096, type="number", minimum=0),
        "force_prepare": Param(False, type="boolean"),
    },
    tags=["mlops", "day3", "spark"],
    default_args={"execution_timeout": timedelta(minutes=40)},
)
def spark_train_pipeline():
    prepare = BashOperator(
        task_id="spark_prepare",
        bash_command=(
            f"python {JOBS}/spark_prepare.py"
            " --master '{{ params.master }}'"
            " --dataset {{ params.dataset }}"
            " --rows {{ params.rows }}"
            " {{ '--force' if params.force_prepare else '' }}"
        ),
    )
    train = BashOperator(
        task_id="spark_train",
        bash_command=(
            f"python {JOBS}/spark_train.py"
            " --master '{{ params.master }}'"
            " --dataset {{ params.dataset }}"
            " --rows {{ params.rows }}"
            " --max-iter {{ params.max_iter }}"
            " --reg-param {{ params.reg_param }}"
            " --price-per-node-hour {{ params.price_per_node_hour }}"
        ),
    )
    prepare >> train


spark_train_pipeline()