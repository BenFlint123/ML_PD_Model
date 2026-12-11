"""LightGBM-specific tests for LightGBMBinaryClassifier.

The general BinaryClassifier contract (validation, shapes, labels, clone, Pipeline)
is covered for every model in test_classifier_contract.py. This file covers the
hyperparameter plumbing, equivalence with plain LightGBM, tuning, and a regression
test against the predictions of the old LightGbmModelBuilder
(tests/test_data/LGBM_baseline_results.xlsx).
"""

from __future__ import annotations

from pathlib import Path

import lightgbm as lgbm
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from lib.model_development import LightGBMBinaryClassifier


NAMED_HYPERPARAMETERS = {
    "num_leaves": 15,
    "max_depth": 4,
    "learning_rate": 0.05,
    "n_estimators": 30,
    "random_state": 7,
    "min_child_samples": 10,
    "reg_lambda": 0.5,
}
QUIET = {"verbose": -1}
BASELINE_PATH = Path(__file__).parent / "test_data" / "LGBM_baseline_results.xlsx"


# ----------------------------------------------------------------------------
# Hyperparameters
# ----------------------------------------------------------------------------
class TestHyperparameters:
    def test_get_params_exposes_named_hyperparameters_and_extras(self):
        expected = {*NAMED_HYPERPARAMETERS, "lgbm_params"}
        assert set(LightGBMBinaryClassifier().get_params()) == expected

    @pytest.mark.parametrize("name, value", NAMED_HYPERPARAMETERS.items())
    def test_named_hyperparameter_reaches_backend(self, make_lgbm, X, y, name, value):
        model = make_lgbm(**{name: value}).fit(X, y)
        assert model.trained_model_.get_params()[name] == value

    def test_lgbm_params_reach_backend(self, make_lgbm, X, y):
        extras = {"verbose": -1, "subsample": 0.8, "subsample_freq": 1}
        model = make_lgbm(lgbm_params=extras).fit(X, y)
        backend = model.trained_model_.get_params()
        assert {k: backend[k] for k in extras} == extras

    def test_unset_hyperparameters_use_lightgbm_defaults(self, X, y):
        model = LightGBMBinaryClassifier(lgbm_params=QUIET).fit(X, y)
        backend = model.trained_model_.get_params()
        defaults = lgbm.LGBMClassifier().get_params()
        for name in NAMED_HYPERPARAMETERS:
            assert backend[name] == defaults[name], name

    def test_setting_a_hyperparameter_twice_raises(self, make_lgbm, X, y):
        model = make_lgbm(learning_rate=0.1, lgbm_params={"learning_rate": 0.2})
        with pytest.raises(ValueError, match="learning_rate"):
            model.fit(X, y)

    def test_fit_does_not_modify_lgbm_params(self, make_lgbm, X, y):
        extras = {"verbose": -1}
        model = make_lgbm(lgbm_params=extras)
        model.fit(X, y)
        assert model.lgbm_params is extras
        assert extras == {"verbose": -1}

    def test_backend_is_a_fitted_lgbm_classifier(self, make_lgbm, X, y):
        model = make_lgbm().fit(X, y)
        assert isinstance(model.trained_model_, lgbm.LGBMClassifier)


# ----------------------------------------------------------------------------
# Equivalence and tuning
# ----------------------------------------------------------------------------
class TestLightGBMBehaviour:
    def test_matches_plain_lightgbm(self, make_lgbm, X, y):
        settings = {"n_estimators": 20, "num_leaves": 7, "random_state": 0}
        ours = make_lgbm(**settings).fit(X, y).predict_proba(X)
        plain = lgbm.LGBMClassifier(**settings, **QUIET).fit(X, y).predict_proba(X)
        np.testing.assert_allclose(ours, plain)

    def test_set_params_changes_the_backend(self, make_lgbm, X, y):
        model = make_lgbm().set_params(learning_rate=0.01).fit(X, y)
        assert model.trained_model_.learning_rate == 0.01

    def test_pipeline_set_params_reaches_the_backend(self, make_lgbm, X, y):
        pipe = Pipeline([("scale", StandardScaler()), ("model", make_lgbm())])
        pipe.set_params(model__learning_rate=0.05).fit(X, y)
        assert pipe.named_steps["model"].trained_model_.learning_rate == 0.05

    def test_grid_search_tunes_named_hyperparameters(self, make_lgbm, X, y):
        pipe = Pipeline([("scale", StandardScaler()), ("model", make_lgbm())])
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
    model = LightGBMBinaryClassifier(random_state=42, lgbm_params=QUIET)
    return model.fit(baseline["X_train"], baseline["y_train"])


@pytest.mark.parametrize("split", ["train", "test"])
def test_predictions_match_old_builder_baseline(baseline, baseline_model, split):
    X = baseline[f"X_{split}"]
    expected = baseline[f"pred_{split}"].iloc[:, 0].to_numpy()
    actual = baseline_model.predict_proba(X)[:, 1]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
