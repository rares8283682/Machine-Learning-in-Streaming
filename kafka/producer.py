import csv
import json
import os
import time
from kafka import KafkaProducer

producer = KafkaProducer(
    bootstrap_servers="localhost:9092",
    value_serializer=lambda v: json.dumps(v).encode("utf-8"),
)

base_dir = os.path.join(os.path.dirname(__file__), "..", "data")
full_csv = os.path.join(base_dir, "creditcard.csv")
sample_csv = os.path.join(base_dir, "creditcard_sample.csv")
csv_path = full_csv if os.path.exists(full_csv) else sample_csv

topic = "transactions-ml"
print(f"starting producer from {os.path.basename(csv_path)} -> '{topic}'...")

count = 0
try:
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # this helps us converting numeric strings to float and drop the label 'Class' for inference
            event = {k: float(v) for k, v in row.items() if k != "Class"}
            producer.send(topic, value=event)
            count += 1
            if count % 50 == 0:
                print(f"sent {count} transactions...")
            time.sleep(0.05)

except KeyboardInterrupt:
    print("\nproducer stopped.")
finally:
    producer.flush()
    producer.close()
    print(f"done, sent {count} transactions.")
