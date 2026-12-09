"""Tests for the sklearn-compatible estimators in lib.model_development.

Covers the abstract contract (StatisticalModel, BinaryClassifier) through its
concrete LightGBM implementation, plus a regression test against the predictions
produced by the old LightGbmModelBuilder (tests/test_data/LGBM_baseline_results.xlsx).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import lightgbm as lgbm
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone, is_classifier
from sklearn.datasets import make_classification
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from lib.model_development import (
    BinaryClassifier,
    LightGBMBinaryClassifier,
    StatisticalModel,
)


FEATURES = [f"x{i}" for i in range(5)]
# Small, quiet, seeded model so the suite stays fast, log-free and deterministic.
FAST_PARAMS = {
    "n_estimators": 20,
    "num_leaves": 7,
    "random_state": 0,
    "lgbm_params": {"verbose": -1},
}
NAMED_HYPERPARAMETERS = {
    "num_leaves": 15,
    "max_depth": 4,
    "learning_rate": 0.05,
    "n_estimators": 30,
    "random_state": 7,
    "min_child_samples": 10,
    "reg_lambda": 0.5,
}
BASELINE_PATH = Path(__file__).parent / "test_data" / "LGBM_baseline_results.xlsx"

ModelFactory = Callable[..., LightGBMBinaryClassifier]


# ----------------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------------
@pytest.fixture
def X_y() -> tuple[pd.DataFrame, np.ndarray]:
    """Imbalanced binary problem, roughly the Taiwan default rate."""
    X, y = make_classification(
        n_samples=300,
        n_features=len(FEATURES),
        n_informative=3,
        n_redundant=0,
        weights=[0.78],
        random_state=0,
    )
    return pd.DataFrame(X, columns=FEATURES), y


@pytest.fixture
def X(X_y) -> pd.DataFrame:
    return X_y[0]


@pytest.fixture
def y(X_y) -> np.ndarray:
    return X_y[1]


@pytest.fixture
def make_model() -> ModelFactory:
    """Factory for a fast model; keyword overrides replace FAST_PARAMS entries."""

    def _make(**overrides) -> LightGBMBinaryClassifier:
        return LightGBMBinaryClassifier(**{**FAST_PARAMS, **overrides})

    return _make


@pytest.fixture
def model(make_model) -> LightGBMBinaryClassifier:
    return make_model()


@pytest.fixture
def fitted_model(model, X, y) -> LightGBMBinaryClassifier:
    return model.fit(X, y)


# ----------------------------------------------------------------------------
# Class hierarchy
# ----------------------------------------------------------------------------
class TestClassHierarchy:
    @pytest.mark.parametrize("abstract_cls", [StatisticalModel, BinaryClassifier])
    def test_abstract_classes_cannot_be_instantiated(self, abstract_cls):
        with pytest.raises(TypeError, match="abstract"):
            abstract_cls()

    def test_lightgbm_inherits_the_contract(self):
        assert issubclass(LightGBMBinaryClassifier, BinaryClassifier)
        assert issubclass(LightGBMBinaryClassifier, StatisticalModel)

    def test_sklearn_recognises_it_as_a_classifier(self, model):
        # Drives stratified CV, classifier scorers and meta-estimator checks.
        assert is_classifier(model)


# ----------------------------------------------------------------------------
# fit: input validation and fitted attributes
# ----------------------------------------------------------------------------
class TestFit:
    def test_returns_self(self, model, X, y):
        assert model.fit(X, y) is model

    def test_sets_fitted_attributes_from_dataframe(self, fitted_model):
        np.testing.assert_array_equal(fitted_model.classes_, [0, 1])
        assert fitted_model.n_features_in_ == len(FEATURES)
        np.testing.assert_array_equal(fitted_model.feature_names_in_, FEATURES)
        assert isinstance(fitted_model.trained_model_, lgbm.LGBMClassifier)

    def test_numpy_X_has_no_feature_names(self, model, X, y):
        model.fit(X.to_numpy(), y)
        assert model.n_features_in_ == len(FEATURES)
        assert not hasattr(model, "feature_names_in_")

    @pytest.mark.parametrize(
        "to_y",
        [
            pytest.param(lambda y: y, id="ndarray"),
            pytest.param(lambda y: pd.Series(y, name="target"), id="series"),
            pytest.param(lambda y: pd.DataFrame({"target": y}), id="one-col-frame"),
            pytest.param(lambda y: y.reshape(-1, 1), id="column-vector"),
        ],
    )
    def test_accepts_column_like_y(self, model, X, y, to_y):
        # y_train.csv loads as a one-column DataFrame, so this must work.
        model.fit(X, to_y(y))
        np.testing.assert_array_equal(model.classes_, [0, 1])

    def test_rejects_1d_X(self, model, X, y):
        with pytest.raises(ValueError, match="2-D"):
            model.fit(X["x0"], y)

    @pytest.mark.parametrize(
        "make_y",
        [
            pytest.param(lambda n: np.zeros(n), id="one-class"),
            pytest.param(lambda n: np.arange(n) % 3, id="three-classes"),
        ],
    )
    def test_rejects_non_binary_target(self, model, X, make_y):
        with pytest.raises(ValueError, match="2 classes"):
            model.fit(X, make_y(len(X)))

    def test_rejects_missing_target_values(self, model, X, y):
        y_with_nan = y.astype(float)
        y_with_nan[0] = np.nan
        with pytest.raises(ValueError, match="missing values"):
            model.fit(X, y_with_nan)

    def test_rejects_X_y_length_mismatch(self, model, X, y):
        with pytest.raises(ValueError, match="inconsistent numbers of samples"):
            model.fit(X, y[:-1])


# ----------------------------------------------------------------------------
# predict / predict_proba
# ----------------------------------------------------------------------------
class TestPredict:
    @pytest.mark.parametrize("method", ["predict", "predict_proba"])
    def test_unfitted_model_raises(self, model, X, method):
        with pytest.raises(NotFittedError):
            getattr(model, method)(X)

    def test_predict_proba_is_a_valid_distribution(self, fitted_model, X):
        proba = fitted_model.predict_proba(X)
        assert proba.shape == (len(X), 2)
        assert np.all((proba >= 0) & (proba <= 1))
        np.testing.assert_allclose(proba.sum(axis=1), 1.0)

    def test_predict_applies_half_threshold_to_positive_class(self, fitted_model, X):
        proba = fitted_model.predict_proba(X)
        expected = fitted_model.classes_[(proba[:, 1] >= 0.5).astype(int)]
        np.testing.assert_array_equal(fitted_model.predict(X), expected)

    def test_predict_returns_original_string_labels(self, model, X, y):
        labels = np.where(y == 1, "default", "good")
        model.fit(X, labels)
        np.testing.assert_array_equal(model.classes_, ["default", "good"])
        assert set(model.predict(X)) <= {"default", "good"}

    def test_positive_class_is_the_label_that_sorts_last(self, make_model, X, y):
        # Same data, labels swapped: column 1 must follow classes_[1].
        p_numeric = make_model().fit(X, y).predict_proba(X)
        p_swapped = make_model().fit(X, 1 - y).predict_proba(X)
        np.testing.assert_allclose(p_numeric[:, 1], p_swapped[:, 0], atol=1e-12)

    def test_rejects_1d_X(self, fitted_model, X):
        with pytest.raises(ValueError, match="2-D"):
            fitted_model.predict_proba(X["x0"])

    def test_rejects_wrong_number_of_columns(self, model, X, y):
        # NumPy throughout, so this hits the feature-count check, not the names check.
        model.fit(X.to_numpy(), y)
        with pytest.raises(ValueError, match="features"):
            model.predict_proba(X.iloc[:, :-1].to_numpy())

    @pytest.mark.parametrize(
        "change_columns",
        [
            pytest.param(lambda X: X[X.columns[::-1]], id="reordered"),
            pytest.param(lambda X: X.drop(columns="x0"), id="missing"),
            pytest.param(lambda X: X.rename(columns={"x0": "other"}), id="renamed"),
        ],
    )
    def test_rejects_columns_not_seen_in_fit(self, fitted_model, X, change_columns):
        with pytest.raises(ValueError, match="feature names"):
            fitted_model.predict_proba(change_columns(X))


# ----------------------------------------------------------------------------
# Hyperparameters
# ----------------------------------------------------------------------------
class TestHyperparameters:
    def test_get_params_exposes_named_hyperparameters_and_extras(self):
        expected = {*NAMED_HYPERPARAMETERS, "lgbm_params"}
        assert set(LightGBMBinaryClassifier().get_params()) == expected

    @pytest.mark.parametrize("name, value", NAMED_HYPERPARAMETERS.items())
    def test_named_hyperparameter_reaches_backend(self, make_model, X, y, name, value):
        model = make_model(**{name: value}).fit(X, y)
        assert model.trained_model_.get_params()[name] == value

    def test_lgbm_params_reach_backend(self, make_model, X, y):
        extras = {"verbose": -1, "subsample": 0.8, "subsample_freq": 1}
        model = make_model(lgbm_params=extras).fit(X, y)
        backend = model.trained_model_.get_params()
        assert {k: backend[k] for k in extras} == extras

    def test_unset_hyperparameters_use_lightgbm_defaults(self, X, y):
        model = LightGBMBinaryClassifier(lgbm_params={"verbose": -1}).fit(X, y)
        backend = model.trained_model_.get_params()
        defaults = lgbm.LGBMClassifier().get_params()
        for name in NAMED_HYPERPARAMETERS:
            assert backend[name] == defaults[name], name

    def test_setting_a_hyperparameter_twice_raises(self, make_model, X, y):
        model = make_model(learning_rate=0.1, lgbm_params={"learning_rate": 0.2})
        with pytest.raises(ValueError, match="learning_rate"):
            model.fit(X, y)

    def test_fit_does_not_change_constructor_params(self, model, X, y):
        extras = model.lgbm_params
        before = model.get_params()
        model.fit(X, y)
        assert model.get_params() == before
        assert model.lgbm_params is extras
        assert extras == {"verbose": -1}


# ----------------------------------------------------------------------------
# sklearn integration
# ----------------------------------------------------------------------------
class TestSklearnIntegration:
    def test_clone_copies_params_but_not_fitted_state(self, fitted_model):
        cloned = clone(fitted_model)
        assert cloned.get_params() == fitted_model.get_params()
        assert not hasattr(cloned, "trained_model_")
        assert not hasattr(cloned, "classes_")

    def test_set_params_changes_the_backend(self, model, X, y):
        model.set_params(learning_rate=0.01).fit(X, y)
        assert model.trained_model_.learning_rate == 0.01

    def test_matches_plain_lightgbm(self, fitted_model, X, y):
        raw_params = {k: v for k, v in FAST_PARAMS.items() if k != "lgbm_params"}
        raw = lgbm.LGBMClassifier(**raw_params, **FAST_PARAMS["lgbm_params"])
        expected = raw.fit(X, y).predict_proba(X)
        np.testing.assert_allclose(fitted_model.predict_proba(X), expected)

    def test_same_random_state_gives_same_predictions(self, make_model, X, y):
        first = make_model(random_state=1).fit(X, y).predict_proba(X)
        second = make_model(random_state=1).fit(X, y).predict_proba(X)
        np.testing.assert_array_equal(first, second)

    def test_works_as_a_pipeline_step(self, model, X, y):
        pipe = Pipeline([("scale", StandardScaler()), ("model", model)])
        pipe.set_params(model__learning_rate=0.05).fit(X, y)
        assert pipe.predict_proba(X).shape == (len(X), 2)
        assert pipe.named_steps["model"].trained_model_.learning_rate == 0.05

    def test_grid_search_tunes_named_hyperparameters(self, model, X, y):
        pipe = Pipeline([("scale", StandardScaler()), ("model", model)])
        grid = {"model__learning_rate": [0.05, 0.1], "model__num_leaves": [3, 7]}
        search = GridSearchCV(pipe, grid, cv=3, scoring="roc_auc").fit(X, y)
        backend = search.best_estimator_.named_steps["model"].trained_model_
        assert backend.learning_rate == search.best_params_["model__learning_rate"]
        assert backend.num_leaves == search.best_params_["model__num_leaves"]


# ----------------------------------------------------------------------------
# Regression test against the old LightGbmModelBuilder
# ----------------------------------------------------------------------------
@pytest.fixture(scope="module")
def baseline() -> dict[str, pd.DataFrame]:
    """Data and predictions saved from the old builder (LGBMClassifier, seed 42)."""
    # Every sheet was written with its index as the first column.
    return pd.read_excel(BASELINE_PATH, sheet_name=None, index_col=0)


@pytest.fixture(scope="module")
def baseline_model(baseline) -> LightGBMBinaryClassifier:
    # The old builder used LightGBM defaults plus random_state=42.
    model = LightGBMBinaryClassifier(random_state=42, lgbm_params={"verbose": -1})
    return model.fit(baseline["X_train"], baseline["y_train"])


@pytest.mark.parametrize("split", ["train", "test"])
def test_predictions_match_old_builder_baseline(baseline, baseline_model, split):
    X = baseline[f"X_{split}"]
    expected = baseline[f"pred_{split}"].iloc[:, 0].to_numpy()
    actual = baseline_model.predict_proba(X)[:, 1]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
