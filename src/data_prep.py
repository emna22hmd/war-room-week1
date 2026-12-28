
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "california_housing_raw.csv"

def load_and_split_data():
    # Charger le dataset
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset introuvable : {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)

    X = df.drop("MedHouseVal", axis=1)
    y = df["MedHouseVal"]

    # Séparer AVANT le scaling pour éviter le data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    features_to_scale = ["MedInc", "HouseAge"]

    X_train = X_train.copy()
    X_test = X_test.copy()

    # Ajuster le scaler uniquement sur les données d'entraînement
    X_train.loc[:, features_to_scale] = scaler.fit_transform(
        X_train[features_to_scale]
    )
    # Appliquer les paramètres du train au jeu de test
    X_test.loc[:, features_to_scale] = scaler.transform(
        X_test[features_to_scale]
    )

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_and_split_data()
    print(f"Training data shape: {X_train.shape}")
