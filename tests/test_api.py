
import pytest


def test_health_endpoint(client):

    response = client.get("/health")

    assert response.status_code == 200

    assert response.json() == {
        "status": "healthy",
    }


def test_predict_endpoint(client):

    response = client.post(
        "/predict",
        json={"flow_rate": 30.0},
    )

    assert response.status_code == 200

    body = response.json()

    assert set(body.keys()) == {
        "predicted_fill_time",
    }

    assert body["predicted_fill_time"] == (
        pytest.approx(11.0)
    )


@pytest.mark.parametrize(
    "payload",
    [
        {"flow_rate": 100.0},
        {"flow_rate": 0.0},
        {"flow_rate": "30"},
        {"flow_rate": None},
        {},
        {"flow_rate": 30.0, "temperature": 250},
    ],
)
def test_predict_invalid_request(client, payload):

    response = client.post(
        "/predict",
        json=payload,
    )

    assert response.status_code == 422

    assert "detail" in response.json()


def test_predict_wrong_method(client):

    response = client.get("/predict")

    assert response.status_code == 405


def test_unknown_endpoint(client):

    response = client.get("/unknown")

    assert response.status_code == 404


def test_repeated_predictions(client):

    payload = {"flow_rate": 30.0}

    response1 = client.post("/predict", json=payload)
    response2 = client.post("/predict", json=payload)

    assert response1.status_code == 200
    assert response2.status_code == 200

    assert response1.json() == response2.json()
