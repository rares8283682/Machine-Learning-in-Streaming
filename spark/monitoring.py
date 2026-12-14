import json
import os
import joblib
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, from_json
from pyspark.sql.types import DoubleType, StructField, StructType

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "model", "fraud_model.joblib")
STATS_PATH = os.path.join(BASE_DIR, "model", "baseline_stats.json")

FEATURE_COLS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
EVENT_SCHEMA = StructType([StructField(c, DoubleType(), True) for c in FEATURE_COLS])

model = joblib.load(MODEL_PATH)
with open(STATS_PATH, "r") as f:
    baseline = json.load(f)


def monitor_batch(batch_df, batch_id):
    if batch_df.isEmpty():
        return

    pdf = batch_df.toPandas()
    preds = model.predict(pdf[FEATURE_COLS])
    batch_mean_amt = pdf["Amount"].mean()
    batch_v1_mean = pdf["V1"].mean()
    batch_fraud_rate = float(preds.mean())
    amt_drift = abs(batch_mean_amt - baseline["mean_amount"]) > baseline["mean_amount"] * 0.5
    v1_drift = abs(batch_v1_mean - baseline["v1_mean"]) > 0.8
    pred_drift = batch_fraud_rate > baseline["fraud_rate"] * 2.0

    status = "DRIFT DETECTED" if (amt_drift or v1_drift or pred_drift) else "OK"
    print(
        f"Batch {batch_id} [{status}] | n={len(pdf)} | "
        f"mean_amt=${batch_mean_amt:.2f} (base ${baseline['mean_amount']:.2f}) | "
        f"v1_mean={batch_v1_mean:.2f} (base {baseline['v1_mean']:.2f}) | "
        f"pred_fraud_rate={batch_fraud_rate:.1%} (base {baseline['fraud_rate']:.1%})"
    )


def main():
    spark = (
        SparkSession.builder
        .appName("Phase3_DriftMonitoring")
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
        .option("maxOffsetsPerTrigger", 50)
        .load()
    )

    events_df = (
        raw_df
        .select(from_json(col("value").cast("string"), EVENT_SCHEMA).alias("data"))
        .select("data.*")
        .dropna()
    )

    query = (
        events_df.writeStream
        .foreachBatch(monitor_batch)
        .option("checkpointLocation", os.path.join(BASE_DIR, "checkpoints", "monitoring"))
        .start()
    )

    print("phase 3 (drift monitoring) started. Watching stream vs baseline...")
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
