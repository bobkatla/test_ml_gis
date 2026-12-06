
from fastapi.testclient import TestClient

from app.main import create_app

import joblib
import numpy as np
import pytest

from sklearn.linear_model import LinearRegression


@pytest.fixture
def fitted_model():

    X = np.array([
        [10.0],
        [20.0],
        [30.0],
        [40.0],
        [50.0],
    ])

    y = 20 - 0.3 * X[:, 0]

    model = LinearRegression()
    model.fit(X, y)

    return model


@pytest.fixture
def model_path(tmp_path, fitted_model):

    path = tmp_path / "model.joblib"

    joblib.dump(fitted_model, path)

    return path

@pytest.fixture
def client(model_path):

    app = create_app(
        model_path=model_path,
    )

    with TestClient(app) as test_client:

        yield test_client