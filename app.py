# API untuk prediksi kerusakan mesin CNC
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

MODEL_PATH = "model.joblib"
FEATURES = ["air_temp_k", "process_temp_k", "rotational_speed_rpm", "torque_nm", "tool_wear_min"]

# model dibaca sekali saat aplikasi start
model = joblib.load(MODEL_PATH)
app = FastAPI(title="Machine Failure Prediction API")


# format input: kelima fitur wajib diisi
class MachineData(BaseModel):
    air_temp_k: float
    process_temp_k: float
    rotational_speed_rpm: float
    torque_nm: float
    tool_wear_min: float


# cek apakah API hidup
@app.get("/health")
def health():
    return {"status": "ok"}


# prediksi kerusakan dan peluangnya untuk satu mesin
@app.post("/predict")
def predict(data: MachineData):
    row = pd.DataFrame([data.model_dump()])[FEATURES]
    prediction = int(model.predict(row)[0])
    probability = float(model.predict_proba(row)[0][1])
    return {"prediction": prediction, "failure_probability": round(probability, 4)}
