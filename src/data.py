
import numpy as np


def generate_data(
    n_samples: int = 1000,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:

    rng = np.random.default_rng(random_state)

    X = rng.uniform(
        low=10,
        high=50,
        size=(n_samples, 1),
    )

    noise = rng.normal(
        loc=0,
        scale=0.5,
        size=n_samples,
    )

    y = 20 - 0.3 * X[:, 0] + noise

    return X, y
