
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="ML Inference API")


class PredictionRequest(BaseModel):
    features: list[float]


class PredictionResponse(BaseModel):
    prediction: float


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    # Replace with actual model inference
    result = sum(request.features)

    return PredictionResponse(prediction=result)
