# app.py - Airline Ticket Pricing API for Hugging Face Space

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import pandas as pd
import numpy as np

# -----------------------------
# Load model artifacts
# -----------------------------

try:
    model = joblib.load("model.joblib")
    scaler = joblib.load("scaler.joblib")
    print("Loaded model.joblib and scaler.joblib successfully.")
except Exception as e:
    print("Failed to load model artifacts:", e)
    model = None
    scaler = None

# -----------------------------
# Label encoders (from your current api.py)
# -----------------------------

LABEL_ENCODERS_DATA = {
    "airline": {
        "SpiceJet": 1,
        "Vistara": 2,
        "AirAsia": 0,
        "Indigo": 3,
        "AirIndia": 4,
        "GOFIRST": 5,
    },
    "sourcecity": {
        "Delhi": 0,
        "Mumbai": 1,
        "Bangalore": 2,
        "Kolkata": 3,
        "Hyderabad": 4,
        "Chennai": 5,
    },
    "departuretime": {
        "Morning": 2,
        "Afternoon": 0,
        "Evening": 1,
        "Night": 3,
        "EarlyMorning": 4,
        "LateNight": 5,
    },
    "stops": {
        "zero": 0,
        "one": 1,
        "twoormore": 2,
    },
    "arrivaltime": {
        "Morning": 2,
        "Afternoon": 0,
        "Evening": 1,
        "Night": 3,
        "EarlyMorning": 4,
        "LateNight": 5,
    },
    "destinationcity": {
        "Mumbai": 0,
        "Delhi": 1,
        "Bangalore": 2,
        "Kolkata": 3,
        "Hyderabad": 4,
        "Chennai": 5,
    },
    "class": {
        "Economy": 0,
        "Business": 1,
    },
}

# 注意：这里的列名要和训练 scaler/model 时完全一致
FEATURE_ORDER = [
    "airline",
    "source_city",
    "departure_time",
    "stops",
    "arrival_time",
    "destination_city",
    "class",
    "duration",
    "days_left",
]

# -----------------------------
# FastAPI app and schemas
# -----------------------------

app = FastAPI(
    title="Airline Ticket Pricing API (Hugging Face)",
    version="1.0.0",
    description="FastAPI endpoint for predicting airline ticket prices using a Linear Regression model.",
)

class PriceRequest(BaseModel):
    airline: str = Field(..., examples=["SpiceJet"])
    sourcecity: str = Field(..., examples=["Delhi"])
    destinationcity: str = Field(..., examples=["Mumbai"])
    departuretime: str = Field(..., examples=["Morning"])
    arrivaltime: str = Field(..., examples=["Night"])
    stops: str = Field(..., examples=["zero"])
    class_: str = Field(..., alias="class", examples=["Economy"])
    duration: float = Field(..., ge=0.5, examples=[2.17])
    daysleft: int = Field(..., ge=1, examples=[1])

class PriceResponse(BaseModel):
    predicted_price: float
    currency: str = "INR"
    confidence: float = 0.9052

# -----------------------------
# Helper functions
# -----------------------------

def encode_request_to_dataframe(req: PriceRequest) -> pd.DataFrame:
    """Encode a single request object into a one-row DataFrame with
    column names matching the training phase.
    """
    try:
        encoded = {
            "airline": LABEL_ENCODERS_DATA["airline"].get(req.airline, 0),
            # 下游列名是 source_city，值来自 sourcecity encoder
            "source_city": LABEL_ENCODERS_DATA["sourcecity"].get(req.sourcecity, 0),
            "departure_time": LABEL_ENCODERS_DATA["departuretime"].get(req.departuretime, 0),
            "stops": LABEL_ENCODERS_DATA["stops"].get(req.stops, 0),
            "arrival_time": LABEL_ENCODERS_DATA["arrivaltime"].get(req.arrivaltime, 0),
            "destination_city": LABEL_ENCODERS_DATA["destinationcity"].get(req.destinationcity, 0),
            "class": LABEL_ENCODERS_DATA["class"].get(req.class_, 0),
            "duration": float(req.duration),
            "days_left": int(req.daysleft),
        }
    except KeyError as e:
        raise HTTPException(status_code=400, detail=f"Invalid category in field: {e}")

    # Ensure column order is consistent with training
    row = [encoded[f] for f in FEATURE_ORDER]
    df = pd.DataFrame([row], columns=FEATURE_ORDER)
    return df

def predict_price(df: pd.DataFrame) -> float:
    if model is None or scaler is None:
        raise HTTPException(status_code=500, detail="Model artifacts are not loaded.")
    try:
        X_scaled = scaler.transform(df)
        pred = float(model.predict(X_scaled)[0])
        return pred
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")

# -----------------------------
# Routes
# -----------------------------

@app.get("/")
async def root():
    return {
        "status": "OK",
        "message": "Airline Ticket Pricing API on Hugging Face.",
        "docs": "/docs",
    }

@app.post("/predict", response_model=PriceResponse)
async def predict(req: PriceRequest):
    df = encode_request_to_dataframe(req)
    pred = predict_price(df)
    return PriceResponse(predicted_price=round(pred, 2))

# For HF Spaces,通常不需要手动运行 uvicorn，平台会自己起服务
# if __name__ == "__main__":
#     import uvicorn
#     uvicorn.run("app:app", host="0.0.0.0", port=7860, reload=False)
