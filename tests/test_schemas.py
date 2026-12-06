
import pytest
from pydantic import ValidationError

from src.api.schemas import (
    PredictionRequest,
    PredictionResponse,
)


def test_valid_prediction_request():

    request = PredictionRequest(flow_rate=30.0)

    assert request.flow_rate == 30.0


@pytest.mark.parametrize("flow_rate", [10.0, 50.0])
def test_valid_boundary_values(flow_rate):

    request = PredictionRequest(flow_rate=flow_rate)

    assert request.flow_rate == flow_rate


@pytest.mark.parametrize(
    "flow_rate",
    [-10.0, 0.0, 9.99, 50.01, 100.0],
)
def test_invalid_flow_rate(flow_rate):

    with pytest.raises(ValidationError):
        PredictionRequest(flow_rate=flow_rate)


@pytest.mark.parametrize(
    "flow_rate",
    ["30", "invalid", None, []],
)
def test_invalid_input_type(flow_rate):

    with pytest.raises(ValidationError):
        PredictionRequest(flow_rate=flow_rate)


def test_missing_input():

    with pytest.raises(ValidationError):
        PredictionRequest()


def test_extra_field():

    with pytest.raises(ValidationError):
        PredictionRequest(
            flow_rate=30.0,
            temperature=250.0,
        )


def test_prediction_response():

    response = PredictionResponse(
        predicted_fill_time=11.0,
    )

    assert response.model_dump() == {
        "predicted_fill_time": 11.0,
    }
