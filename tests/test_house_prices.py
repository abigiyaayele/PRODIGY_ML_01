"""Fast tests with a small made-up table, so the Kaggle file is not needed."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

sys.path.append(str(Path(__file__).parents[1] / "script"))
from house_prices import FEATURES, TARGET, build_model, load_data, split_data


@pytest.fixture
def houses():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.uniform(1, 100, size=(50, len(FEATURES))), columns=FEATURES)
    return X, X.sum(axis=1) * 1000


def test_load_data_keeps_only_the_features_and_the_price(tmp_path, houses):
    X, y = houses
    path = tmp_path / "train.csv"
    X.assign(**{TARGET: y, "Street": "Pave"}).to_csv(path, index=False)
    loaded_X, loaded_y = load_data(path)
    assert list(loaded_X.columns) == FEATURES
    assert loaded_y.name == TARGET


def test_split_has_no_house_in_both_parts(houses):
    X_train, X_test, y_train, y_test = split_data(*houses)
    assert len(X_test) == 10
    assert set(X_train.index).isdisjoint(X_test.index)


def test_scaling_uses_only_the_training_averages(houses):
    X_train, X_test, y_train, _ = split_data(*houses)
    model = build_model(LinearRegression()).fit(X_train, y_train)
    before = model.named_steps["standardscaler"].mean_.copy()
    model.predict(X_test + 1000)
    np.testing.assert_allclose(before, X_train.mean())
    np.testing.assert_allclose(before, model.named_steps["standardscaler"].mean_)


def test_missing_values_get_the_training_average(houses):
    X, y = houses
    model = build_model(LinearRegression()).fit(X, y)
    missing, average = X.head(1).copy(), X.head(1).copy()
    missing["GarageArea"] = np.nan
    average["GarageArea"] = X["GarageArea"].mean()
    np.testing.assert_allclose(model.predict(missing), model.predict(average))
