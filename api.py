import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict
from src.config import MODEL_PATH, FEATURES

app = FastAPI(title="ShopSense AI API", version="1.0.0")
artifact = None

class SessionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    Administrative: int
    Administrative_Duration: float
    Informational: int
    Informational_Duration: float
    ProductRelated: int
    ProductRelated_Duration: float
    BounceRates: float
    ExitRates: float
    PageValues: float
    SpecialDay: float
    Month: str
    OperatingSystems: int
    Browser: int
    Region: int
    TrafficType: int
    VisitorType: str
    Weekend: bool

@app.on_event("startup")
def load_model():
    global artifact
    if MODEL_PATH.exists():
        artifact = joblib.load(MODEL_PATH)

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": artifact is not None}

@app.post("/predict")
def predict(session: SessionInput):
    if artifact is None:
        raise HTTPException(status_code=503, detail="Model is not loaded. Train the model first.")
    row = pd.DataFrame([session.model_dump()], columns=FEATURES)
    probability = float(artifact["pipeline"].predict_proba(row)[0, 1])
    threshold = float(artifact["threshold"])
    return {
        "prediction": int(probability >= threshold),
        "purchase_probability": probability,
        "threshold": threshold,
        "confidence": max(probability, 1 - probability),
        "interpretation": "Likely purchase" if probability >= threshold else "Unlikely purchase"
    }
