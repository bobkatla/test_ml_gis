
import pytest

from src.api.service import PredictionService


def test_service_loads_model(model_path):

    service = PredictionService(
        model_path=model_path,
    )

    assert service.model.n_features_in_ == 1


@pytest.mark.parametrize(
    "flow_rate, expected",
    [
        (10.0, 17.0),
        (20.0, 14.0),
        (30.0, 11.0),
        (40.0, 8.0),
        (50.0, 5.0),
    ],
)
def test_service_prediction(
    model_path,
    flow_rate,
    expected,
):

    service = PredictionService(
        model_path=model_path,
    )

    prediction = service.predict(flow_rate)

    assert prediction == pytest.approx(expected)
    assert isinstance(prediction, float)


def test_service_missing_model(tmp_path):

    missing_path = tmp_path / "missing.joblib"

    with pytest.raises(FileNotFoundError):
        PredictionService(
            model_path=missing_path,
        )
