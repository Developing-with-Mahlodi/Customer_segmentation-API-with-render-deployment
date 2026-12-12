"""FastAPI service that serves the saved model"""

# Importing Relevant libraries
from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.config import PIPELINE_PATH

ml_state = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    ml_state.update(joblib.load(PIPELINE_PATH)) # Load once at startup
    print(f"Loaded model: {ml_state['model_name']}")
    yield
    ml_state.clear()

app = FastAPI(title="Customer Segmentation API", lifespan=lifespan)

class CustomerInput(BaseModel):
    age: int = Field(..., ge=18, le=100, examples=[29])
    annual_income_k: float = Field(..., ge=0, le=500, examples=[45.0])
    spending_score: float = Field(..., ge=1, le=100, examples=[72.0])
    recency_days: int = Field(..., ge=0, examples=[5])
    purchase_frequency: int = Field(..., ge=0, examples=[11])
    membership_years: float = Field(..., ge=0, le=60, examples=[1.5])

@app.get("/")
def home():
    return {"message": "Customer Segmentation API. Go to /docs to try it."}

@app.get("/health")
def health():
    return {"status": "ok", "model": ml_state.get("model_name")}

@app.post("/predict")
def predict(customer: CustomerInput):
    df = pd.DataFrame([customer.model_dump()])
    X_scaled = ml_state["scaler"].transform(df[ml_state["features"]])
    X_pca = ml_state["pca"].transform(X_scaled)
    label = int(ml_state["model"].predict(X_pca)[0])
    return {"segment_id": label, "segment_name": ml_state["segment_names"][label]}