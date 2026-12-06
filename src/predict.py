
from pathlib import Path

import joblib
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "artifacts" / "model.joblib"


def main():

    model = joblib.load(MODEL_PATH)

    X_new = np.array([
        [15.0],
        [25.0],
        [35.0],
        [45.0],
    ])

    predictions = model.predict(X_new)

    for flow_rate, fill_time in zip(
        X_new[:, 0],
        predictions,
    ):
        print(
            f"Flow rate: {flow_rate:.1f}, "
            f"Predicted fill time: {fill_time:.2f}"
        )


if __name__ == "__main__":
    main()
