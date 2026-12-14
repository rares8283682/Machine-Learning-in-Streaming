# Lab — Machine Learning on Streams

You will build a **real-time Machine Learning pipeline** using **Kafka** and **Spark Structured Streaming**, and apply ML concepts on **continuous data streams**.

---


## Concepts Covered

This lab integrates all major concepts seen in the course:

### Streaming & Systems
- Kafka topics, partitions, offsets
- Kafka producers and consumers
- Kafka → Spark integration
- Continuous data ingestion

### Stream Processing
- Spark Structured Streaming
- Streaming DataFrames
- Stateless vs stateful computations (conceptual)
- Micro-batch execution model

### Machine Learning on Streams
- Streaming inference
- Anomaly detection
- Drift monitoring
- Model behavior over time

---

## Data
The data used in this lab is **Credit Card Fraud Detection** on Kaggle : 
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud?resource=

---

## Lab Structure

The lab is divided into **three progressive phases**, each increasing in difficulty.

You are strongly encouraged to complete the phases **in order**.

---

## 🔹 Phase 1 — Streaming Inference

### Objective
Apply a pre-trained ML model to **each incoming event** in real time.

### What you will do
- Stream events from Kafka into Spark
- Load a pre-trained ML model
- Apply the model to streaming events
- Output predictions continuously

### Key ideas
- One event → one prediction
- Low-latency inference
- No retraining in this phase

---

## 🔹 Phase 2 — Anomaly Detection on Streams

### Objective
Detect **unusual events** in streaming data.

### What you will do
- Define what “normal” behavior looks like
- Compute simple statistics on the stream
- Flag events that deviate significantly
- Output anomalies in real time

### Key ideas
- Anomalies are detected at the **event level**
- Not all ML requires labeled data
- Streaming systems must react immediately

---

## 🔹 Phase 3 — Drift Monitoring

### Objective
Monitor how data and model behavior change **over time**.

### What you will do
- Track prediction statistics over the stream
- Observe long-term changes
- Detect potential concept drift
- Discuss mitigation strategies

### Key ideas
- Drift happens gradually
- Models degrade silently
- Monitoring is essential in production ML

---

## End-to-End Pipeline

Events
↓
Kafka
↓
Spark Structured Streaming
↓
ML Model
↓
Predictions
↓
Alerts / Decisions


Kafka transports events.  
Spark processes streams.  
ML makes decisions.

---

## Requirements

- Docker
- Python 3.9+
- Kafka running via Docker
- Spark available (local or Docker)

---


---

## How to Run

1. **Start Kafka and create the topic:**
   ```bash
   docker compose up -d
   docker compose exec kafka kafka-topics --bootstrap-server kafka:29092 --create --if-not-exists --topic transactions-ml --partitions 1 --replication-factor 1
   ```
2. **Train the baseline model & generate sample data** *(already pre-generated; if you download Kaggle's `data/creditcard.csv`, re-running this trains on it automatically)*:
   ```bash
   python3 train_model.py
   ```
3. **Stream transactions into Kafka:**
   ```bash
   python3 kafka/producer.py
   ```
4. **Run each phase in its own terminal:**
   - **Phase 1 — Streaming Inference:** `python3 spark/stream_inference.py`
   - **Phase 2 — Anomaly Detection:** `python3 spark/anomaly_detection.py`
   - **Phase 3 — Drift Monitoring:** `python3 spark/monitoring.py`

*(To replay from the beginning on any phase, delete its checkpoint folder under `checkpoints/` first.)*

---

## Implementation Summary & Observations

### Phase 1 — Streaming Inference (`spark/stream_inference.py`)
- Loads a pre-trained `StandardScaler + LogisticRegression` pipeline (`model/fraud_model.joblib`).
- Uses `foreachBatch` to score each micro-batch of incoming transactions and flag predicted frauds (`prediction == 1`) with their probability.
- **Result:** On the 370-event sample stream, Batch 0 scored all incoming events and flagged 46 high-probability fraud transactions in real time without retraining.

### Phase 2 — Anomaly Detection (`spark/anomaly_detection.py`)
- Uses unsupervised z-score statistics (`z_amount`, `z_v1`) against `model/baseline_stats.json` — no class labels required.
- Flags any event with `|z_amount| > 3.0` or `|z_v1| > 3.0` (e.g., extreme spikes like `$2,450.00` with `z_amount = 8.39` and `$3,100.00` with `z_amount = 10.74`).

### Phase 3 — Drift Monitoring (`spark/monitoring.py`)
- Processes micro-batches (`maxOffsetsPerTrigger = 50`) and compares live batch statistics (`mean_amt`, `v1_mean`, `pred_fraud_rate`) against the training baseline.
- **Observation:** Early batches stay `[OK]` around the baseline (`mean_amt` ~$110–$156, `v1_mean` ~-0.25, `pred_fraud_rate` ~4–10%). As the shifted tail arrives, `DRIFT DETECTED` triggers.
- **Mitigation strategies:**
  1. **Alerting & human review** when feature means or predicted positive rates cross thresholds.
  2. **Scheduled or triggered retraining** on recent labeled data (`train_model.py` + hot-reloading the updated model artifact).
  3. **Sliding-window baselines** so seasonal spending shifts don't cause false alarms.
