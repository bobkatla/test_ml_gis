
import numpy as np

from src.data import generate_data


def test_data_shape():

    X, y = generate_data(n_samples=100)

    assert X.shape == (100, 1)
    assert y.shape == (100,)


def test_feature_range():

    X, _ = generate_data(n_samples=100)

    assert np.all(X >= 10)
    assert np.all(X <= 50)


def test_data_reproducibility():

    X1, y1 = generate_data(random_state=42)
    X2, y2 = generate_data(random_state=42)

    np.testing.assert_array_equal(X1, X2)
    np.testing.assert_array_equal(y1, y2)


def test_data_contains_finite_values():

    X, y = generate_data()

    assert np.isfinite(X).all()
    assert np.isfinite(y).all()
