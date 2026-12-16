"""GLM-specific tests for RegularisedLogitClassifier (statsmodels backend).

The general BinaryClassifier contract (validation, shapes, labels, clone, Pipeline,
single-row prediction) is covered in test_classifier_contract.py. This file covers
hyperparameter validation, equivalence with statsmodels and sklearn, inference,
the intercept, regularisation, refit and per-feature penalty weights.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    PerfectSeparationWarning,
)

from lib.model_development import RegularisedLogitClassifier


# Big enough to push every penalised coefficient to exactly 0 on the X_y fixture.
HUGE_ALPHA = 10.0
# Drops two of the five features on the X_y fixture, keeping x0, x1 and x2.
SELECTING_ALPHA = 0.05


def statsmodels_logit(X, y, with_constant=True):
    """Reference fit: plain statsmodels GLM, no wrapper."""
    design = sm.add_constant(X, has_constant="add") if with_constant else X
    return sm.GLM(y, design, family=sm.families.Binomial()).fit()


def sklearn_logit(X, y, **params):
    """Reference fit with sklearn; returns [intercept, *coefficients]."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # saga convergence chatter at tight tol
        model = LogisticRegression(max_iter=50_000, tol=1e-12, **params).fit(X, y)
    return np.r_[model.intercept_, model.coef_.ravel()]


# ----------------------------------------------------------------------------
# Hyperparameters
# ----------------------------------------------------------------------------
class TestHyperparameters:
    def test_get_params_lists_every_hyperparameter(self):
        expected = {
            "alpha",
            "l1_wt",
            "penalty_weights",
            "maxiter",
            "fit_intercept",
            "refit",
        }
        assert set(RegularisedLogitClassifier().get_params()) == expected

    @pytest.mark.parametrize(
        "params, message",
        [
            pytest.param({"alpha": -1.0}, "alpha", id="negative-alpha"),
            pytest.param({"l1_wt": -0.1}, "l1_wt", id="l1_wt-below-0"),
            pytest.param({"l1_wt": 1.5}, "l1_wt", id="l1_wt-above-1"),
        ],
    )
    def test_invalid_hyperparameters_raise_at_fit_not_init(self, X, y, params, message):
        model = RegularisedLogitClassifier(**params)  # constructing must not raise
        with pytest.raises(ValueError, match=message):
            model.fit(X, y)

    def test_rejects_fit_arguments(self, make_glm, X, y):
        # Hyperparameters live in the constructor, where get_params/clone see them.
        with pytest.raises(TypeError, match="maxiter"):
            make_glm().fit(X, y, maxiter=5)

    def test_maxiter_limits_unpenalised_fit(self, make_glm, X, y):
        backend = make_glm(maxiter=2).fit(X, y).trained_model_
        assert backend.fit_history["iteration"] == 2

    def test_maxiter_limits_penalised_fit(self, make_glm, X, y):
        with pytest.warns(ConvergenceWarning):
            make_glm(alpha=0.01, maxiter=1).fit(X, y)


# ----------------------------------------------------------------------------
# Unpenalised fit (alpha == 0): full inference
# ----------------------------------------------------------------------------
class TestUnpenalisedFit:
    def test_matches_statsmodels(self, make_glm, X, y):
        ours = make_glm().fit(X, y).trained_model_.params
        np.testing.assert_allclose(ours, statsmodels_logit(X, y).params)

    def test_matches_sklearn_without_penalty(self, make_glm, X, y):
        ours = make_glm().fit(X, y).trained_model_.params
        np.testing.assert_allclose(ours, sklearn_logit(X, y, C=np.inf), atol=1e-6)

    def test_provides_inference(self, make_glm, X, y):
        backend = make_glm().fit(X, y).trained_model_
        assert list(backend.params.index) == ["const", *X.columns]
        assert np.all(np.isfinite(backend.bse)) and np.all(backend.bse > 0)
        assert "coef" in backend.summary().as_text()

    def test_numpy_X_gives_same_fit_as_dataframe(self, make_glm, X, y):
        # A duplicated intercept only warns when unpenalised, so check the shape too.
        from_numpy = make_glm().fit(X.to_numpy(), y).trained_model_.params
        from_frame = make_glm().fit(X, y).trained_model_.params
        assert len(from_numpy) == X.shape[1] + 1
        np.testing.assert_allclose(from_numpy, from_frame)

    def test_without_intercept(self, make_glm, X, y):
        backend = make_glm(fit_intercept=False).fit(X, y).trained_model_
        assert list(backend.params.index) == list(X.columns)
        reference = statsmodels_logit(X, y, with_constant=False).params
        np.testing.assert_allclose(backend.params, reference)

    def test_missing_X_values_raise(self, make_glm, X, y):
        X_with_nan = X.copy()
        X_with_nan.iloc[0, 0] = np.nan
        with pytest.raises(ValueError, match="Input X contains NaN"):
            make_glm().fit(X_with_nan, y)

    def test_perfect_separation_warns(self, make_glm, X, y):
        X_separable = X.assign(x0=np.where(y == 1, 5.0, -5.0))
        with pytest.warns(PerfectSeparationWarning):
            make_glm().fit(X_separable, y)


# ----------------------------------------------------------------------------
# Penalised fit (alpha > 0)
# ----------------------------------------------------------------------------
class TestRegularisation:
    @pytest.mark.parametrize(
        "l1_wt",
        [
            pytest.param(0.0, id="ridge"),
            pytest.param(0.5, id="elastic-net"),
            pytest.param(1.0, id="lasso"),
        ],
    )
    def test_matches_sklearn_elastic_net(self, make_glm, X, y, l1_wt):
        # statsmodels averages the loss and scales the penalty by alpha; sklearn
        # sums the loss and scales it by C. Same objective when C = 1 / (n * alpha).
        alpha = 0.01
        ours = make_glm(alpha=alpha, l1_wt=l1_wt).fit(X, y).trained_model_.params
        reference = sklearn_logit(
            X, y, l1_ratio=l1_wt, C=1 / (len(y) * alpha), solver="saga"
        )
        np.testing.assert_allclose(ours, reference, atol=1e-3)

    def test_penalised_fit_has_no_inference(self, make_glm, X, y):
        backend = make_glm(alpha=0.01).fit(X, y).trained_model_
        assert not hasattr(backend, "bse")

    def test_ridge_shrinks_without_zeroing(self, make_glm, X, y):
        ridge = make_glm(alpha=0.1, l1_wt=0.0).fit(X, y).trained_model_.params
        unpenalised = statsmodels_logit(X, y).params
        features = ridge.drop("const")
        assert (features != 0).all()
        assert features.abs().sum() < unpenalised.drop("const").abs().sum()

    def test_lasso_drops_weak_features(self, make_glm, X, y):
        params = make_glm(alpha=SELECTING_ALPHA).fit(X, y).trained_model_.params
        assert list(params.index[params != 0]) == ["const", "x0", "x1", "x2"]

    def test_integer_alpha_behaves_like_float(self, make_glm, X, y):
        as_int = make_glm(alpha=1).fit(X, y).trained_model_.params
        as_float = make_glm(alpha=1.0).fit(X, y).trained_model_.params
        np.testing.assert_array_equal(as_int, as_float)

    def test_grid_search_tunes_alpha_and_l1_wt(self, make_glm, X, y):
        pipe = Pipeline([("scale", StandardScaler()), ("model", make_glm())])
        pipe.set_output(transform="pandas")
        grid = {"model__alpha": [0, 1, 0.001, 0.01], "model__l1_wt": [0.5, 1.0]}
        search = GridSearchCV(pipe, grid, cv=3, scoring="roc_auc").fit(X, y)
        best = search.best_estimator_.named_steps["model"]
        assert best.alpha == search.best_params_["model__alpha"]
        assert best.l1_wt == search.best_params_["model__l1_wt"]


# ----------------------------------------------------------------------------
# refit (post-lasso)
# ----------------------------------------------------------------------------
class TestRefit:
    def test_refit_gives_inference(self, make_glm, X, y):
        backend = make_glm(alpha=SELECTING_ALPHA, refit=True).fit(X, y).trained_model_
        assert "coef" in backend.summary().as_text()
        kept = np.asarray(backend.params) != 0
        assert np.all(np.asarray(backend.bse)[kept] > 0)

    def test_refit_equals_unpenalised_fit_on_selected_features(self, make_glm, X, y):
        selected = make_glm(alpha=SELECTING_ALPHA).fit(X, y).trained_model_.params
        kept = [name for name in selected.index[selected != 0] if name != "const"]
        refitted = make_glm(alpha=SELECTING_ALPHA, refit=True).fit(X, y)
        refit_params = np.asarray(refitted.trained_model_.params)
        reference = statsmodels_logit(X[kept], y).params
        # Refit params are positional: [const, x0, ..., x4] with dropped ones at 0.
        positions = [0, *(1 + X.columns.get_indexer(kept))]
        np.testing.assert_allclose(refit_params[positions], reference, atol=1e-6)
        dropped = np.setdiff1d(np.arange(len(refit_params)), positions)
        assert np.all(refit_params[dropped] == 0)

    def test_refit_is_ignored_when_unpenalised(self, make_glm, X, y):
        with_refit = make_glm(refit=True).fit(X, y).predict_proba(X)
        without = make_glm().fit(X, y).predict_proba(X)
        np.testing.assert_array_equal(with_refit, without)

    def test_refit_model_predicts(self, make_glm, X, y):
        model = make_glm(alpha=SELECTING_ALPHA, refit=True).fit(X, y)
        proba = model.predict_proba(X)
        assert proba.shape == (len(X), 2)
        np.testing.assert_allclose(model.predict_proba(X.iloc[[0]]), proba[[0]])


# ----------------------------------------------------------------------------
# penalty_weights
# ----------------------------------------------------------------------------
class TestPenaltyWeights:
    def test_zero_weight_forces_feature_into_model(self, make_glm, X, y):
        model = make_glm(alpha=HUGE_ALPHA, penalty_weights={"x0": 0.0}).fit(X, y)
        params = model.trained_model_.params
        # Everything except the forced feature is dropped...
        assert (params.drop(["const", "x0"]) == 0).all()
        # ...and the forced feature gets its unpenalised estimate.
        reference = statsmodels_logit(X[["x0"]], y).params
        np.testing.assert_allclose(params[["const", "x0"]], reference, atol=1e-4)

    def test_intercept_is_never_penalised(self, make_glm, X, y):
        params = make_glm(alpha=HUGE_ALPHA).fit(X, y).trained_model_.params
        assert (params.drop("const") == 0).all()
        # With no features left, the intercept is logit(default rate).
        logit_rate = np.log(y.mean() / (1 - y.mean()))
        assert params["const"] == pytest.approx(logit_rate, abs=1e-4)

    def test_no_weights_equals_all_weights_one(self, make_glm, X, y):
        all_ones = dict.fromkeys(X.columns, 1.0)
        default = make_glm(alpha=0.01).fit(X, y).trained_model_.params
        explicit = make_glm(alpha=0.01, penalty_weights=all_ones).fit(X, y)
        np.testing.assert_allclose(default, explicit.trained_model_.params)

    def test_penalised_fit_works_on_numpy_X_without_weights(self, make_glm, X, y):
        model = make_glm(alpha=0.01).fit(X.to_numpy(), y)
        assert model.predict_proba(X.to_numpy()).shape == (len(X), 2)

    def test_weights_with_numpy_X_raise(self, make_glm, X, y):
        model = make_glm(alpha=0.01, penalty_weights={"x0": 0.0})
        with pytest.raises(ValueError, match="DataFrame"):
            model.fit(X.to_numpy(), y)

    def test_unknown_feature_name_raises(self, make_glm, X, y):
        model = make_glm(alpha=0.01, penalty_weights={"typo": 0.0})
        with pytest.raises(ValueError, match="typo"):
            model.fit(X, y)

    @pytest.mark.parametrize("bad_weight", [-1.0, np.nan, np.inf])
    def test_invalid_weight_raises(self, make_glm, X, y, bad_weight):
        model = make_glm(alpha=0.01, penalty_weights={"x0": bad_weight})
        with pytest.raises(ValueError, match="finite and >= 0"):
            model.fit(X, y)

    def test_fit_does_not_modify_penalty_weights(self, make_glm, X, y):
        weights = {"x0": 0.0}
        model = make_glm(alpha=0.01, penalty_weights=weights)
        model.fit(X, y)
        assert model.penalty_weights is weights
        assert weights == {"x0": 0.0}
