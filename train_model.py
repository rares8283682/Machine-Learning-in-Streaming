import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

os.makedirs("data", exist_ok=True)
os.makedirs("model", exist_ok=True)

FEATURE_COLS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]


def generate_sample_dataset(n_normal=250, n_fraud=20, n_drift=100):
    """Create a realistic credit-card-fraud-like dataset with normal, fraud, anomaly, and drifted rows."""
    rng = np.random.default_rng(42)
    normal_v = rng.normal(0, 1.0, size=(n_normal, 28))
    normal_amt = rng.gamma(shape=2.0, scale=35.0, size=n_normal)
    normal_t = np.sort(rng.uniform(0, 3600, size=n_normal))
    normal_y = np.zeros(n_normal, dtype=int)
    fraud_v = rng.normal(0, 1.0, size=(n_fraud, 28))
    fraud_v[:, 0] -= 3.5
    fraud_v[:, 1] += 2.8
    fraud_v[:, 2] -= 3.0
    fraud_amt = rng.uniform(250, 900, size=n_fraud)
    fraud_t = rng.uniform(100, 3600, size=n_fraud)
    fraud_y = np.ones(n_fraud, dtype=int)
    base_v = np.vstack([normal_v, fraud_v])
    base_amt = np.concatenate([normal_amt, fraud_amt])
    base_t = np.concatenate([normal_t, fraud_t])
    base_y = np.concatenate([normal_y, fraud_y])

    order = np.argsort(base_t)
    base_v, base_amt, base_t, base_y = base_v[order], base_amt[order], base_t[order], base_y[order]
    base_amt[50] = 2450.00
    base_amt[140] = 3100.00

    drift_v = rng.normal(0, 1.2, size=(n_drift, 28))
    drift_v[:, 0] -= 2.2
    drift_v[:, 1] += 1.6
    drift_amt = rng.gamma(shape=3.0, scale=120.0, size=n_drift)
    drift_t = np.sort(rng.uniform(3601, 5400, size=n_drift))
    drift_y = (rng.random(n_drift) < 0.25).astype(int)

    all_v = np.vstack([base_v, drift_v])
    all_amt = np.concatenate([base_amt, drift_amt])
    all_t = np.concatenate([base_t, drift_t])
    all_y = np.concatenate([base_y, drift_y])

    df = pd.DataFrame(all_v, columns=[f"V{i}" for i in range(1, 29)])
    df.insert(0, "Time", np.round(all_t, 2))
    df["Amount"] = np.round(all_amt, 2)
    df["Class"] = all_y
    return df


def main():
    full_csv = os.path.join("data", "creditcard.csv")
    sample_csv = os.path.join("data", "creditcard_sample.csv")

    if os.path.exists(full_csv):
        print(f"Found {full_csv}, training on it...")
        df = pd.read_csv(full_csv).sample(n=20000, random_state=42)
        train_df = df
    else:
        print(f"Generating {sample_csv} (same schema as Kaggle creditcard.csv)...")
        df = generate_sample_dataset()
        df.to_csv(sample_csv, index=False)
        train_df = df.iloc[:270]

    X = train_df[FEATURE_COLS]
    y = train_df["Class"]

    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
    model.fit(X, y)

    joblib.dump(model, os.path.join("model", "fraud_model.joblib"))

    stats = {
        "mean_amount": float(train_df["Amount"].mean()),
        "std_amount": float(train_df["Amount"].std()),
        "p99_amount": float(train_df["Amount"].quantile(0.99)),
        "v1_mean": float(train_df["V1"].mean()),
        "v1_std": float(train_df["V1"].std()),
        "fraud_rate": float(train_df["Class"].mean()),
    }
    with open(os.path.join("model", "baseline_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    print("Saved model/fraud_model.joblib and model/baseline_stats.json")
    print("baseline stats:", stats)


if __name__ == "__main__":
    main()
