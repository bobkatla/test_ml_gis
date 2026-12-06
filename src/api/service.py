
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LinearRegression


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "artifacts" / "model.joblib"


class PredictionService:

    def __init__(self, model_path: Path = MODEL_PATH):

        self.model: LinearRegression = joblib.load(model_path)

    def predict(self, flow_rate: float) -> float:

        X = np.array(
            [[flow_rate]],
            dtype=np.float64,
        )

        prediction = self.model.predict(X)

        return float(prediction[0])
