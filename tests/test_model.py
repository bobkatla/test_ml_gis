
import joblib
import numpy as np
import pytest

from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split

from src.data import generate_data


def test_model_learns_coefficients():

    X, y = generate_data(
        n_samples=1000,
        random_state=42,
    )

    model = LinearRegression()
    model.fit(X, y)

    assert model.intercept_ == pytest.approx(
        20.0, abs=0.2
    )

    assert model.coef_[0] == pytest.approx(
        -0.3, abs=0.01
    )


def test_model_prediction_quality():

    X, y = generate_data(
        n_samples=1000,
        random_state=42,
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    rmse = root_mean_squared_error(
        y_test,
        y_pred,
    )

    assert rmse < 0.65


def test_model_serialisation(fitted_model, model_path):

    X = np.array([
        [15.0],
        [30.0],
        [45.0],
    ])

    original_predictions = fitted_model.predict(X)

    loaded_model = joblib.load(model_path)

    loaded_predictions = loaded_model.predict(X)

    np.testing.assert_allclose(
        original_predictions,
        loaded_predictions,
        rtol=1e-10,
        atol=1e-10,
    )


def test_training_pipeline(tmp_path, monkeypatch):

    from src import train

    artifact_path = tmp_path / "model.joblib"

    monkeypatch.setattr(
        train,
        "ARTIFACT_DIR",
        tmp_path,
    )

    monkeypatch.setattr(
        train,
        "MODEL_PATH",
        artifact_path,
    )

    # Disable interactive plotting during testing.
    monkeypatch.setattr(
        train,
        "plot_results",
        lambda *args, **kwargs: None,
    )

    train.main()

    assert artifact_path.exists()

    model = joblib.load(artifact_path)

    prediction = model.predict([[30.0]])

    assert prediction[0] == pytest.approx(
        11.0, abs=0.2
    )
