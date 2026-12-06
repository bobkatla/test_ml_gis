
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from src.api.schemas import (
    PredictionRequest,
    PredictionResponse,
)
from src.api.service import PredictionService


@asynccontextmanager
async def lifespan(app: FastAPI):

    # Startup
    app.state.prediction_service = PredictionService()

    print("ML model loaded successfully.")

    yield

    # Shutdown
    del app.state.prediction_service

    print("ML model released.")


app = FastAPI(
    title="Testing LR Prediction API",
    description="Predict filling time from injection flow rate.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post(
    "/predict",
    response_model=PredictionResponse,
)
def predict(
    data: PredictionRequest,
    request: Request,
) -> PredictionResponse:

    service = request.app.state.prediction_service

    prediction = service.predict(data.flow_rate)

    return PredictionResponse(
        predicted_fill_time=prediction,
    )
