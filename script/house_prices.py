"""The parts of the house price project that the notebook and the tests share."""
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["GrLivArea", "BedroomAbvGr", "FullBath", "OverallQual", "YearBuilt", "GarageArea"]
TARGET = "SalePrice"


def load_data(path):
    """Read the Kaggle training file and split it into features and price."""
    df = pd.read_csv(path)
    return df[FEATURES], df[TARGET]


def split_data(X, y):
    """Keep 20% of the houses for one final test."""
    return train_test_split(X, y, test_size=0.2, random_state=42)


def build_model(regressor):
    """Fill missing values, scale, then predict.

    Because these steps are in one pipeline, the averages always come from the
    training data only. The test data never changes them.
    """
    return make_pipeline(SimpleImputer(strategy="mean"), StandardScaler(), regressor)
