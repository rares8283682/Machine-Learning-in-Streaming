import json
import os
from pyspark.sql import SparkSession
from pyspark.sql.functions import abs as spark_abs, col, from_json, lit, round as spark_round
from pyspark.sql.types import DoubleType, StructField, StructType

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATS_PATH = os.path.join(BASE_DIR, "model", "baseline_stats.json")

FEATURE_COLS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
EVENT_SCHEMA = StructType([StructField(c, DoubleType(), True) for c in FEATURE_COLS])

with open(STATS_PATH, "r") as f:
    baseline = json.load(f)


def main():
    spark = (
        SparkSession.builder
        .appName("Phase2_AnomalyDetection")
        .config("spark.jars.packages", "org.apache.spark:spark-sql-kafka-0-10_2.13:4.1.1")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    raw_df = (
        spark.readStream
        .format("kafka")
        .option("kafka.bootstrap.servers", "localhost:9092")
        .option("subscribe", "transactions-ml")
        .option("startingOffsets", "earliest")
        .load()
    )

    events_df = (
        raw_df
        .select(from_json(col("value").cast("string"), EVENT_SCHEMA).alias("data"))
        .select("data.*")
        .dropna()
    )

    scored_df = events_df.withColumn(
        "z_amount",
        spark_round((col("Amount") - lit(baseline["mean_amount"])) / lit(baseline["std_amount"]), 2),
    ).withColumn(
        "z_v1",
        spark_round((col("V1") - lit(baseline["v1_mean"])) / lit(baseline["v1_std"]), 2),
    )

    anomalies_df = scored_df.filter(
        (spark_abs(col("z_amount")) > 3.0) | (spark_abs(col("z_v1")) > 3.0)
    ).select("Time", "Amount", "z_amount", "V1", "z_v1")

    query = (
        anomalies_df.writeStream
        .outputMode("append")
        .format("console")
        .option("truncate", "false")
        .option("checkpointLocation", os.path.join(BASE_DIR, "checkpoints", "anomaly"))
        .start()
    )

    print("phase 2 (anomaly detection) started. Flagging events with |z| > 3.0...")
    try:
        query.awaitTermination()
    except (KeyboardInterrupt, Exception):
        pass
    finally:
        if query.isActive:
            query.stop()
        spark.stop()
        print("spark stopped.")


if __name__ == "__main__":
    main()
