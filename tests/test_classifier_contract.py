"""Contract tests every BinaryClassifier must pass, whatever its backend.

Each test runs once per classifier registered in conftest.CLASSIFIERS, via the
parametrised make_classifier fixture. Backend-specific behaviour lives in
test_<backend>_classifier.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone, is_classifier
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils import get_tags

from lib.model_development import BinaryClassifier, StatisticalModel


@pytest.fixture
def model(make_classifier) -> BinaryClassifier:
    return make_classifier()


@pytest.fixture
def fitted_model(model, X, y) -> BinaryClassifier:
    return model.fit(X, y)


@pytest.fixture
def X_with_nan(X) -> pd.DataFrame:
    X = X.copy()
    X.iloc[0, 0] = np.nan
    return X


# ----------------------------------------------------------------------------
# Class hierarchy
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("abstract_cls", [StatisticalModel, BinaryClassifier])
def test_abstract_classes_cannot_be_instantiated(abstract_cls):
    with pytest.raises(TypeError, match="abstract"):
        abstract_cls()


class TestClassHierarchy:
    def test_implements_the_contract(self, model):
        assert isinstance(model, BinaryClassifier)
        assert isinstance(model, StatisticalModel)

    def test_sklearn_recognises_it_as_a_classifier(self, model):
        # Drives stratified CV, classifier scorers and meta-estimator checks.
        assert is_classifier(model)


# ----------------------------------------------------------------------------
# fit: input validation and fitted attributes
# ----------------------------------------------------------------------------
class TestFit:
    def test_returns_self(self, model, X, y):
        assert model.fit(X, y) is model

    def test_sets_fitted_attributes_from_dataframe(self, fitted_model, X):
        np.testing.assert_array_equal(fitted_model.classes_, [0, 1])
        assert fitted_model.n_features_in_ == X.shape[1]
        np.testing.assert_array_equal(fitted_model.feature_names_in_, X.columns)
        assert hasattr(fitted_model, "trained_model_")

    def test_numpy_X_has_no_feature_names(self, model, X, y):
        model.fit(X.to_numpy(), y)
        assert model.n_features_in_ == X.shape[1]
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
        with pytest.raises(ValueError, match="2-dimensional"):
            model.fit(X["x0"], y)

    def test_rejects_one_class_y(self, model, X, y):
        with pytest.raises(ValueError, match="1 class"):
            model.fit(X, np.zeros(len(X)))

    def test_rejects_multiclass_y(self, model, X, y):
        with pytest.raises(ValueError, match="multiclass"):
            model.fit(X, np.arange(len(X)) % 3)

    def test_rejects_missing_target_values(self, model, X, y):
        y_with_nan = y.astype(float)
        y_with_nan[0] = np.nan
        with pytest.raises(ValueError, match="Input y contains NaN"):
            model.fit(X, y_with_nan)

    def test_rejects_none_in_string_target(self, model, X, y):
        # validate_data lets None through in object arrays, so fit must catch it.
        labels = np.where(y == 1, "default", "good").astype(object)
        labels[0] = None
        with pytest.raises(ValueError, match="missing values"):
            model.fit(X, labels)

    def test_nan_in_X_follows_allow_nan_tag(self, model, X_with_nan, y):
        if get_tags(model).input_tags.allow_nan:
            model.fit(X_with_nan, y)
            assert hasattr(model, "trained_model_")
        else:
            with pytest.raises(ValueError, match="Input X contains NaN"):
                model.fit(X_with_nan, y)

    def test_rejects_X_y_length_mismatch(self, model, X, y):
        with pytest.raises(ValueError, match="inconsistent numbers of samples"):
            model.fit(X, y[:-1])

    def test_fit_does_not_change_constructor_params(self, model, X, y):
        before = model.get_params()
        model.fit(X, y)
        assert model.get_params() == before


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
        assert proba.dtype == np.float64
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

    def test_positive_class_is_the_label_that_sorts_last(self, make_classifier, X, y):
        # Same data, labels swapped: column 1 must follow classes_[1].
        p_numeric = make_classifier().fit(X, y).predict_proba(X)
        p_swapped = make_classifier().fit(X, 1 - y).predict_proba(X)
        np.testing.assert_allclose(p_numeric[:, 1], p_swapped[:, 0], atol=1e-6)

    def test_predicts_a_single_row(self, fitted_model, X):
        # Guards against design matrices that depend on the batch (e.g. a GLM
        # intercept that add_constant would skip when every column looks constant).
        proba = fitted_model.predict_proba(X.iloc[[0]])
        assert proba.shape == (1, 2)
        np.testing.assert_allclose(proba, fitted_model.predict_proba(X)[[0]])

    def test_numpy_X_round_trip(self, model, X, y):
        model.fit(X.to_numpy(), y)
        assert model.predict_proba(X.to_numpy()).shape == (len(X), 2)

    def test_rejects_1d_X(self, fitted_model, X):
        with pytest.raises(ValueError, match="2-dimensional"):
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

    @pytest.mark.parametrize("method", ["predict", "predict_proba"])
    def test_nan_in_X_follows_allow_nan_tag(self, fitted_model, X_with_nan, method):
        # A model that can't handle NaN must raise, not return NaN probabilities.
        predict = getattr(fitted_model, method)
        if get_tags(fitted_model).input_tags.allow_nan:
            predictions = predict(X_with_nan)
            assert len(predictions) == len(X_with_nan)
            assert not np.isnan(predictions).any()
        else:
            with pytest.raises(ValueError, match="Input X contains NaN"):
                predict(X_with_nan)


# ----------------------------------------------------------------------------
# sklearn integration
# ----------------------------------------------------------------------------
class TestSklearnIntegration:
    def test_clone_copies_params_but_not_fitted_state(self, fitted_model):
        cloned = clone(fitted_model)
        assert cloned.get_params() == fitted_model.get_params()
        assert not hasattr(cloned, "trained_model_")
        assert not hasattr(cloned, "classes_")

    def test_refitting_gives_identical_predictions(self, make_classifier, X, y):
        first = make_classifier().fit(X, y).predict_proba(X)
        second = make_classifier().fit(X, y).predict_proba(X)
        np.testing.assert_array_equal(first, second)

    def test_works_as_a_pipeline_step(self, model, X, y):
        pipe = Pipeline([("scale", StandardScaler()), ("model", model)])
        pipe.set_output(transform="pandas").fit(X, y)
        assert pipe.predict_proba(X).shape == (len(X), 2)
        np.testing.assert_array_equal(
            pipe.named_steps["model"].feature_names_in_, X.columns
        )
