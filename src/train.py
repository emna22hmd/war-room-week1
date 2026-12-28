
import pickle
from pathlib import Path

import mlflow
import mlflow.xgboost

from xgboost import XGBRegressor
from data_prep import load_and_split_data

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = BASE_DIR / "artifacts"


def train_and_save_model():

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test = load_and_split_data()

    # MLflow configuration
    mlflow.set_tracking_uri("sqlite:///mlruns.db")
    mlflow.set_experiment("California_Housing_XGBoost")

    with mlflow.start_run():

        print("Training XGBoost Regressor...")

        # Model parameters
        params = {
            "n_estimators": 100,
            "max_depth": 3,
            "random_state": 42
        }

        # Log parameters
        mlflow.log_params(params)

        # Train model
        model = XGBRegressor(**params)
        model.fit(X_train, y_train)

        # Evaluate model
        score = model.score(X_test, y_test)
        print(f"Model R2 Score on Test Set: {score:.4f}")

        # Log metric
        mlflow.log_metric("r2_score", score)

        # Log model in MLflow
        mlflow.xgboost.log_model(
            model,
            artifact_path="models"
        )

        # Save model locally (existing functionality)
        model_path = ARTIFACT_DIR / "model.pkl"

        with open(model_path, "wb") as file:
            pickle.dump(model, file)

        print(f"Model successfully saved to: {model_path}")

    return model, score


if __name__ == "__main__":
    train_and_save_model()
