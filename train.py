# training model prediksi kerusakan mesin CNC
import json
import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

# pengaturan dasar
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "ai4i2020.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model.joblib")
METRICS_PATH = os.path.join(BASE_DIR, "metrics.json")
TARGET = "Machine failure"

# konfigurasi terbaik dari eksperimen W&B (rf-exp-3)
N_ESTIMATORS = 50
MAX_DEPTH = 10
SEED = 42

# nama kolom asli di CSV dan nama barunya
RENAME_COLUMNS = {
    "Air temperature [K]": "air_temp_k",
    "Process temperature [K]": "process_temp_k",
    "Rotational speed [rpm]": "rotational_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
}
FEATURES = list(RENAME_COLUMNS.values())


# baca CSV, ganti nama 5 fitur, pisahkan fitur dan target
def load_data():
    df = pd.read_csv(DATA_PATH)
    df = df.rename(columns=RENAME_COLUMNS)
    X = df[FEATURES]
    y = df[TARGET]
    return X, y


# bagi data 80/20 dengan proporsi kelas yang sama
def split_data(X, y):
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)


# latih RandomForest dengan konfigurasi terbaik
def train_model(X_train, y_train):
    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        random_state=SEED,
    )
    model.fit(X_train, y_train)
    return model


# hitung accuracy dan F1 di data testing
def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
    }


# jalankan semua langkah lalu simpan model dan metrics
def main():
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    model = train_model(X_train, y_train)
    metrics = evaluate_model(model, X_test, y_test)

    joblib.dump(model, MODEL_PATH)
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    print("Model disimpan ke", MODEL_PATH)
    print("Metrics:", metrics)


if __name__ == "__main__":
    main()
