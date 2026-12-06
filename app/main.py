
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request

from src.api.schemas import (
    PredictionRequest,
    PredictionResponse,
)

from src.api.service import (
    MODEL_PATH,
    PredictionService,
)


def create_app(
    model_path: Path = MODEL_PATH,
) -> FastAPI:

    @asynccontextmanager
    async def lifespan(app: FastAPI):

        app.state.prediction_service = PredictionService(
            model_path=model_path,
        )

        try:
            yield

        finally:
            del app.state.prediction_service

    app = FastAPI(
        title="Injection Moulding Prediction API",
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

    return app


app = create_app()
