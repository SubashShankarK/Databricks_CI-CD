import builtins
import sys
from pathlib import Path

import pytest
from pyspark.sql import SparkSession

# Add the src folder to Python's import path.
SRC_PATH = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_PATH))

from gpu_transformations import clean_gpu_data


COLUMNS = [
    "gpu_name",
    "Country",
    "Signal",
    "num_gpus",
    "dph_total",
    "Price_Per_GPU",
    "Value_Score",
    "Market_Avg",
    "dlperf",
    "reliability",
]


@pytest.fixture(scope="session")
def spark_fixture():
    # Reuse the active session in Databricks; create a local session on CI runners.
    session = getattr(builtins, "spark", None)
    if session is None:
        session = SparkSession.builder.master("local[1]").appName("GPU-Market-Unit-Tests").getOrCreate()
    yield session
    if "spark" not in dir(builtins):
        session.stop()


def test_gpu_data_cleaning(spark_fixture):
    df = spark_fixture.createDataFrame(
        [
            (" A10 ", " The Netherlands ", " fair_value ", "1", "0.169", "0.169", "1.0", "1.0", "1.0", "0.9")
        ],
        COLUMNS,
    )
    row = clean_gpu_data(df).first()

    assert row["gpu_name"] == "A10"
    assert row["country"] == "The Netherlands"
    assert row["signal"] == "FAIR_VALUE"
    assert row["num_gpus"] == 1
    assert isinstance(row["dph_total"], float)


def test_invalid_gpu_records_are_removed(spark_fixture):
    df = spark_fixture.createDataFrame(
        [
            ("A10", "Netherlands", "FAIR_VALUE", 1, 0.169, 0.169, 1.0, 1.0, 1.0, 0.9),
            ("GTX 1060", "Norway", "FAIR_VALUE", 0, 0.081, 0.081, 1.0, 1.0, 1.0, 0.9),
            ("RTX 2080", "USA", "BUY_SIGNAL", -1, 0.064, 0.064, 1.0, 1.0, 1.0, 0.9),
            ("RTX 3090", "USA", "BUY_SIGNAL", 2, 0.064, None, 1.0, 1.0, 1.0, 0.9),
        ],
        COLUMNS,
    )
    result = clean_gpu_data(df)

    assert result.count() == 1
    assert result.first()["gpu_name"] == "A10"


def test_numeric_column_types(spark_fixture):
    df = spark_fixture.createDataFrame(
        [("A10", "Netherlands", "FAIR_VALUE", "1", "0.169", "0.169", "1.0", "1.0", "1.0", "0.9")],
        COLUMNS,
    )
    result = clean_gpu_data(df)

    assert result.schema["num_gpus"].dataType.simpleString() == "int"
    assert result.schema["dph_total"].dataType.simpleString() == "double"
    assert result.schema["price_per_gpu"].dataType.simpleString() == "double"