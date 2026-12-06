
from pathlib import Path

import joblib
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    r2_score,
)

from src.data import generate_data
from src.visualise import plot_results

import json
import sklearn


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "model.joblib"


def main():

    # 1. Generate synthetic data
    X, y = generate_data(
        n_samples=1000,
        random_state=42,
    )

    # 2. Split the dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    # 3. Train the model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # 4. Evaluate the model
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = root_mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("Model parameters")
    print(f"Intercept: {model.intercept_:.4f}")
    print(f"Coefficient: {model.coef_[0]:.4f}")

    print("\nEvaluation metrics")
    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R²:   {r2:.4f}")

    # 5. Save the model
    ARTIFACT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(model, MODEL_PATH)

    metadata = {
        "model_type": "LinearRegression",
        "sklearn_version": sklearn.__version__,
        "n_samples": 1000,
        "random_state": 42,
        "test_size": 0.2,
        "features": ["flow_rate"],
        "training_domain": {
            "flow_rate": [10, 50]
        },
        "metrics": {
            "mae": float(mae),
            "rmse": float(rmse),
            "r2": float(r2),
        },
    }

    metadata_path = ARTIFACT_DIR / "metadata.json"

    with metadata_path.open("w") as f:
        json.dump(metadata, f, indent=4)

    print(f"\nModel saved to {MODEL_PATH}")

    # 6. Visualise results
    plot_results(model, X_test, y_test)


if __name__ == "__main__":
    main()
