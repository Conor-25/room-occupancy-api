from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

# Load the trained model (same filename you saved from Azure)
model = joblib.load("room_occupancy_model.pkl")

# Define the input schema - must match the features used in training
class RoomFeatures(BaseModel):
    S1_Temp: float
    S2_Temp: float
    S3_Temp: float
    S4_Temp: float
    S1_Light: float
    S2_Light: float
    S3_Light: float
    S4_Light: float
    S1_Sound: float
    S2_Sound: float
    S3_Sound: float
    S4_Sound: float
    S5_CO2: float
    S5_CO2_Slope: float
    S6_PIR: int
    S7_PIR: int

app = FastAPI(title="Room Occupancy API")

@app.get("/")
def root():
    return {"status": "ok", "message": "Room occupancy model is running."}

@app.post("/predict")
def predict(features: RoomFeatures):
    # Arrange features in the same order you used for training X
    x = np.array([[
        features.S1_Temp,
        features.S2_Temp,
        features.S3_Temp,
        features.S4_Temp,
        features.S1_Light,
        features.S2_Light,
        features.S3_Light,
        features.S4_Light,
        features.S1_Sound,
        features.S2_Sound,
        features.S3_Sound,
        features.S4_Sound,
        features.S5_CO2,
        features.S5_CO2_Slope,
        features.S6_PIR,
        features.S7_PIR,
    ]])

    pred = model.predict(x)[0]
    return {"prediction": int(pred)}
