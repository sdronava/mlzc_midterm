
import pickle
from typing import Literal
from pydantic import BaseModel, Field
from typing import Dict, Any

from fastapi import FastAPI
import uvicorn


patient1 =  {
  "age": 58,
  "sex": "m",
  "chestpaintype": "asy",
  "restingbp": 114,
  "cholesterol": 318,
  "fastingbs": "low",
  "restingecg": "st",
  "maxhr": 140,
  "exerciseangina": "n",
  "oldpeak": 4.4,
  "st_slope": "down"
}

class Patient(BaseModel):
    age: int
    sex: Literal["m", "f"]
    chestpaintype: Literal["ata", "nap", "asy",  "ta"]
    restingbp: int
    cholesterol: int
    fastingbs: Literal["low", "high"]
    restingecg: Literal["normal", "st", "lvh"]
    maxhr: int
    exerciseangina: Literal["y", "n"]
    oldpeak: float
    st_slope: Literal["up", "flat", "down"]

class PredictResponse(BaseModel):
    heartdisease_probability: float
    heartdisease: bool


app = FastAPI(title="patient-heartdisease-prediction")

with open('model.bin', 'rb') as f_in:
    pipeline = pickle.load(f_in)


def predict_single(patient):
    result = pipeline.predict_proba(patient)[0, 1]
    return float(result)


@app.post("/predict")
def predict(patient: Patient) -> PredictResponse:
    prob = predict_single(patient.model_dump())

    return PredictResponse(
        heartdisease_probability=prob,
        heartdisease=prob >= 0.5
    )

# @app.post("/predict")
# def predict(patient: Dict[str, Any]):
#     print("patient")
#     prob = predict_single(patient)
#     print(prob)

#     return {
#         "heartdisease_probability": prob,
#         "heartdisease": prob >= 0.5
#     }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=9696)
