from pyspark.sql import functions as f


def clean_gpu_data(df):
    return (
        df.withColumn("gpu_name", f.trim("gpu_name"))
        .withColumn("Country", f.trim("Country"))
        .withColumn("Signal", f.upper(f.trim("Signal")))
        .withColumn("num_gpus", f.col("num_gpus").cast("int"))
        .withColumn("dph_total", f.col("dph_total").cast("double"))
        .withColumn("Price_Per_GPU", f.col("Price_Per_GPU").cast("double"))
        .withColumn("Value_Score", f.col("Value_Score").cast("double"))
        .withColumn("Market_Avg", f.col("Market_Avg").cast("double"))
        .withColumn("dlperf", f.col("dlperf").cast("double"))
        .withColumn("reliability", f.col("reliability").cast("double"))
        .withColumnRenamed("Country", "country")
        .withColumnRenamed("Signal", "signal")
        .withColumnRenamed("Price_Per_GPU", "price_per_gpu")
        .withColumnRenamed("Value_Score", "value_score")
        .withColumnRenamed("Market_Avg", "market_avg")
        .filter(
            f.col("gpu_name").isNotNull()
            & (f.col("gpu_name") != "")
            & f.col("country").isNotNull()
            & (f.col("country") != "")
            & (f.col("num_gpus") > 0)
            & f.col("price_per_gpu").isNotNull()
            & (f.col("price_per_gpu") >= 0)
            & f.col("reliability").between(0, 1)
        )
    )