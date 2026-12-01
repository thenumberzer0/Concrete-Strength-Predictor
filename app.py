import os
from pathlib import Path

import joblib
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).parent

# Same order the model was trained on.
FEATURES = [
    {"key": "cement", "label": "Cement", "unit": "kg/m³"},
    {"key": "slag", "label": "Blast Furnace Slag", "unit": "kg/m³"},
    {"key": "fly_ash", "label": "Fly Ash", "unit": "kg/m³"},
    {"key": "water", "label": "Water", "unit": "kg/m³"},
    {"key": "superplasticizer", "label": "Superplasticizer", "unit": "kg/m³"},
    {"key": "coarse", "label": "Coarse Aggregate", "unit": "kg/m³"},
    {"key": "fine", "label": "Fine Aggregate", "unit": "kg/m³"},
    {"key": "age", "label": "Age", "unit": "days"},
]


def find_model():
    env = os.getenv("MODEL_PATH")
    if env:
        return Path(env)
    default = BASE_DIR / "model" / "concrete_model.pkl"
    if default.exists():
        return default
    found = sorted((BASE_DIR / "model").glob("*.pkl"))  # e.g. "concrete_model (1).pkl"
    return found[0] if found else default


MODEL_PATH = find_model()
model = None
model_error = None
try:
    model = joblib.load(MODEL_PATH)
except Exception as e:  
    model_error = str(e)
    print(f"[startup] Could not load model from {MODEL_PATH}: {e}")


def classify_strength(value: float) -> str:
    if value < 20:
        return "Low predicted strength"
    if value < 40:
        return "Moderate predicted strength"
    if value < 60:
        return "High predicted strength"
    return "Very high predicted strength"


class MixInput(BaseModel):
    cement: float = Field(ge=0)
    slag: float = Field(ge=0)
    fly_ash: float = Field(ge=0)
    water: float = Field(ge=0)
    superplasticizer: float = Field(ge=0)
    coarse: float = Field(ge=0)
    fine: float = Field(ge=0)
    age: float = Field(gt=0)  # days


app = FastAPI(title="Concrete Strength Predictor")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse(
        request,
        "index.html",
        {"features": FEATURES, "model_ready": model is not None},
    )


@app.post("/api/predict")
def predict(mix: MixInput):
    if model is None:
        return JSONResponse(
            status_code=503,
            content={"detail": "The prediction model is not available on the server."},
        )
    values = [getattr(mix, f["key"]) for f in FEATURES]
    try:
        prediction = float(model.predict([values])[0])
    except Exception as e:
        return JSONResponse(status_code=500, content={"detail": f"Prediction failed: {e}"})
    return {"prediction": round(prediction, 2), "category": classify_strength(prediction)}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None, "error": model_error}
