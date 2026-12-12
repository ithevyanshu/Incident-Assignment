"""Step 6: serve incident assignment predictions."""
import os

import mlflow
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

# The model registered by train.py
mlflow.set_tracking_uri("sqlite:///mlflow.db")
model = mlflow.sklearn.load_model(os.getenv("MODEL_URI", "models:/incident-assignment/latest"))

# Confidence needed to auto-assign; the value train.py chose on October
THRESHOLD = float(os.getenv("THRESHOLD", "0.80"))


class Incident(BaseModel):
    short_description: str = Field("VPN connection not working", min_length=1)
    description: str = "Unable to connect to corporate VPN"
    category: str = "Network"
    subcategory: str = "VPN"
    configuration_item: str = "VPN Gateway"
    priority: str = "2 - High"
    location: str = "Gurugram"
    caller_department: str = "Finance"


app = FastAPI(title="Incident Assignment API")


@app.get("/health")
def health():
    return {"status": "ok", "threshold": THRESHOLD}


@app.post("/predict")
def predict(incident: Incident):
    row = incident.model_dump()
    # Same text column that train.py builds
    row["text"] = f"{row['short_description']} {row['description']}"
    probabilities = model.predict_proba(pd.DataFrame([row]))[0]
    top = probabilities.argsort()[::-1][:3]
    suggestions = [{"group": str(model.classes_[i]), "confidence": round(float(probabilities[i]), 3)} for i in top]
    auto = suggestions[0]["confidence"] >= THRESHOLD
    return {
        "assignment_group": suggestions[0]["group"],
        "confidence": suggestions[0]["confidence"],
        "action": "auto_assign" if auto else "agent_review",
        "top_3": suggestions,
    }
