
from pydantic import BaseModel, ConfigDict, Field


class PredictionRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    flow_rate: float = Field(
        ge=10.0,
        le=50.0,
        strict=True,
        description="Injection flow rate in cm³/s",
        examples=[30.0],
    )


class PredictionResponse(BaseModel):

    predicted_fill_time: float = Field(
        description="Predicted filling time in seconds",
    )
