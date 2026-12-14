import os
import joblib
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, from_json
from pyspark.sql.types import DoubleType, StructField, StructType

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "model", "fraud_model.joblib")

FEATURE_COLS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
EVENT_SCHEMA = StructType([StructField(c, DoubleType(), True) for c in FEATURE_COLS])

model = joblib.load(MODEL_PATH)


def predict_batch(batch_df, batch_id):
    if batch_df.isEmpty():
        return

    pdf = batch_df.toPandas()
    X = pdf[FEATURE_COLS]
    pdf["prediction"] = model.predict(X)
    pdf["fraud_prob"] = model.predict_proba(X)[:, 1].round(3)

    frauds = pdf[pdf["prediction"] == 1]
    print(f"\n== batch {batch_id}: {len(pdf)} events | predicted frauds: {len(frauds)} ===")
    if not frauds.empty:
        print(frauds[["Time", "Amount", "V1", "V2", "fraud_prob"]].head(10).to_string(index=False))


def main():
    spark = (
        SparkSession.builder
        .appName("Phase1_StreamingInference")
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

    query = (
        events_df.writeStream
        .foreachBatch(predict_batch)
        .option("checkpointLocation", os.path.join(BASE_DIR, "checkpoints", "inference"))
        .start()
    )

    print("phase 1 (streaming inference) started. It is waiting for events...")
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
