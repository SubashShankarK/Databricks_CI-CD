from pyspark import pipelines as dp
from pyspark.sql import functions as f

from gpu_transformations import clean_gpu_data

catalog = spark.conf.get("pipeline.catalog")
source_path = spark.conf.get("gpu.source_path")
schema_location = spark.conf.get("gpu.schema_location")


@dp.table(name=f"{catalog}.bronze.gpu_market")
def bronze():
    return (
        spark.readStream.format("cloudFiles")
        .option("cloudFiles.format", "csv")
        .option("header", "true")
        .option("cloudFiles.inferColumnTypes", "true")
        .option("cloudFiles.schemaLocation", schema_location)
        .load(source_path)
    )


@dp.table(name=f"{catalog}.silver.gpu_market_cleaned")
def silver():
    return clean_gpu_data(spark.readStream.table(f"{catalog}.bronze.gpu_market"))


@dp.materialized_view(
    name=f"{catalog}.gold.gold_gpu_market_summary",
    comment="Aggregated GPU pricing and performance metrics",
)
def gold_gpu_market_summary():
    df = spark.read.table(f"{catalog}.silver.gpu_market_cleaned")
    return (
        df.groupBy("gpu_name", "country")
        .agg(
            f.sum("num_gpus").alias("total_gpu_units"),
            f.count("*").alias("total_records"),
            f.round(f.avg("price_per_gpu"), 4).alias("avg_price_per_gpu"),
            f.round(f.avg("value_score"), 2).alias("avg_value_score"),
            f.round(f.avg("market_avg"), 4).alias("avg_market_price"),
            f.round(f.avg("dlperf"), 4).alias("avg_dlperf"),
            f.round(f.avg("reliability"), 6).alias("avg_reliability"),
            f.sum(f.when(f.col("signal") == "BUY_SIGNAL", 1).otherwise(0)).alias("buy_signal_records"),
        )
    )
