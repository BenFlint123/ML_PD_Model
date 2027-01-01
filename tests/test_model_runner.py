"""Tests for ModelRunner: construction, validation and run() results."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.datasets import make_classification, make_regression
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from lib.model_development import (
    LightGBMBinaryClassifier,
    ModelRunner,
    RegularisedLogitClassifier,
)


FEATURES = ["a", "b", "c", "d"]
TARGET = "default_flag"
BASE_KEYS = {
    "model",
    "X_train",
    "y_train",
    "pred_train",
    "X_test",
    "y_test",
    "pred_test",
}
HOLDOUT_KEYS = {"X_holdout", "y_holdout", "pred_holdout"}


class RecordingClassifier(ClassifierMixin, BaseEstimator):
    """Minimal classifier that records what fit() received."""

    def fit(self, X, y, **fit_kwargs):
        self.fit_kwargs_ = fit_kwargs
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X):
        return np.tile([0.25, 0.75], (len(X), 1))


# ----------------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------------
@pytest.fixture
def frames() -> dict[str, pd.DataFrame]:
    """Train / test / holdout frames with features, target and an unused ID column."""
    X, y = make_classification(
        n_samples=600,
        n_features=len(FEATURES),
        n_informative=3,
        n_redundant=0,
        weights=[0.78],
        random_state=0,
    )
    df = pd.DataFrame(X, columns=FEATURES)
    df[TARGET] = y
    df["ID"] = np.arange(len(df))  # in the data but not a model input
    return {
        "train": df.iloc[:400].reset_index(drop=True),
        "test": df.iloc[400:500].reset_index(drop=True),
        "holdout": df.iloc[500:].reset_index(drop=True),
    }


@pytest.fixture
def model(make_lgbm) -> LightGBMBinaryClassifier:
    return make_lgbm()


@pytest.fixture
def runner(frames, model) -> ModelRunner:
    return ModelRunner.from_frames(
        frames["train"], frames["test"], FEATURES, TARGET, model
    )


@pytest.fixture
def runner_with_holdout(frames, model) -> ModelRunner:
    return ModelRunner.from_frames(
        frames["train"],
        frames["test"],
        FEATURES,
        TARGET,
        model,
        input_holdout_data=frames["holdout"],
    )


def split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return frame[FEATURES], frame[TARGET]


# ----------------------------------------------------------------------------
# Construction and validation
# ----------------------------------------------------------------------------
class TestConstruction:
    def test_from_frames_selects_features_and_target(self, runner, frames):
        assert list(runner.X_train.columns) == FEATURES
        assert list(runner.X_test.columns) == FEATURES
        for name, y in [("train", runner.y_train), ("test", runner.y_test)]:
            assert isinstance(y, np.ndarray) and y.ndim == 1
            np.testing.assert_array_equal(y, frames[name][TARGET])

    def test_from_frames_matches_direct_construction(self, runner, frames, model):
        direct = ModelRunner(model, *split(frames["train"]), *split(frames["test"]))
        np.testing.assert_array_equal(
            direct.run()["pred_test"], runner.run()["pred_test"]
        )

    def test_from_frames_holdout(self, runner_with_holdout, frames):
        assert list(runner_with_holdout.X_holdout.columns) == FEATURES
        np.testing.assert_array_equal(
            runner_with_holdout.y_holdout, frames["holdout"][TARGET]
        )

    def test_holdout_defaults_to_none(self, runner):
        assert runner.X_holdout is None
        assert runner.y_holdout is None

    @pytest.mark.parametrize(
        "to_y",
        [
            pytest.param(lambda s: s, id="series"),
            pytest.param(lambda s: s.to_frame(), id="one-col-frame"),
            pytest.param(lambda s: s.to_numpy().reshape(-1, 1), id="column-vector"),
        ],
    )
    def test_y_is_flattened_to_1d(self, frames, model, to_y):
        X_train, y_train = split(frames["train"])
        X_test, y_test = split(frames["test"])
        runner = ModelRunner(model, X_train, to_y(y_train), X_test, to_y(y_test))
        assert runner.y_train.ndim == 1
        assert runner.y_test.ndim == 1

    @pytest.mark.parametrize("which", ["train", "test"])
    def test_rejects_X_y_length_mismatch(self, frames, model, which):
        data = {name: list(split(frames[name])) for name in ["train", "test"]}
        data[which][1] = data[which][1].iloc[:-1]
        with pytest.raises(ValueError, match="inconsistent numbers of samples"):
            ModelRunner(model, *data["train"], *data["test"])

    @pytest.mark.parametrize("given", ["X_holdout", "y_holdout"])
    def test_rejects_half_a_holdout_sample(self, frames, model, given):
        X_holdout, y_holdout = split(frames["holdout"])
        holdout = {"X_holdout": X_holdout, "y_holdout": y_holdout}
        with pytest.raises(ValueError, match="X_holdout and y_holdout"):
            ModelRunner(
                model,
                *split(frames["train"]),
                *split(frames["test"]),
                **{given: holdout[given]},
            )

    def test_fit_params_default_is_a_fresh_dict_per_runner(self, frames, model):
        first = ModelRunner(model, *split(frames["train"]), *split(frames["test"]))
        second = ModelRunner(model, *split(frames["train"]), *split(frames["test"]))
        assert first.fit_params == {}
        assert first.fit_params is not second.fit_params

    def test_from_frames_fit_params_none_becomes_empty_dict(self, runner):
        assert runner.fit_params == {}


# ----------------------------------------------------------------------------
# run()
# ----------------------------------------------------------------------------
class TestRun:
    def test_result_keys_without_holdout(self, runner):
        assert set(runner.run()) == BASE_KEYS

    def test_result_keys_with_holdout(self, runner_with_holdout):
        assert set(runner_with_holdout.run()) == BASE_KEYS | HOLDOUT_KEYS

    def test_returns_the_runners_data(self, runner_with_holdout):
        result = runner_with_holdout.run()
        for name in ["train", "test", "holdout"]:
            assert result[f"X_{name}"] is getattr(runner_with_holdout, f"X_{name}")
            assert result[f"y_{name}"] is getattr(runner_with_holdout, f"y_{name}")

    def test_classifier_predictions_are_positive_class_probabilities(
        self, runner_with_holdout
    ):
        result = runner_with_holdout.run()
        fitted = result["model"]
        for name in ["train", "test", "holdout"]:
            pred = result[f"pred_{name}"]
            assert pred.ndim == 1 and len(pred) == len(result[f"X_{name}"])
            expected = fitted.predict_proba(result[f"X_{name}"])[:, 1]
            np.testing.assert_array_equal(pred, expected)

    def test_returns_a_fitted_clone_and_leaves_the_model_untouched(self, runner, model):
        result = runner.run()
        assert result["model"] is not model
        assert hasattr(result["model"], "trained_model_")
        assert runner.model is model
        assert not hasattr(model, "trained_model_")

    def test_running_twice_gives_identical_results(self, runner):
        first, second = runner.run(), runner.run()
        assert first["model"] is not second["model"]
        np.testing.assert_array_equal(first["pred_test"], second["pred_test"])

    def test_fit_params_reach_fit(self, frames):
        weights = np.ones(len(frames["train"]))
        runner = ModelRunner.from_frames(
            frames["train"],
            frames["test"],
            FEATURES,
            TARGET,
            RecordingClassifier(),
            fit_params={"sample_weight": weights},
        )
        fitted = runner.run()["model"]
        assert fitted.fit_kwargs_["sample_weight"] is weights

    def test_fit_params_reach_a_pipeline_step(self, frames):
        weights = np.ones(len(frames["train"]))
        pipe = Pipeline([("scale", StandardScaler()), ("model", RecordingClassifier())])
        runner = ModelRunner.from_frames(
            frames["train"],
            frames["test"],
            FEATURES,
            TARGET,
            pipe,
            fit_params={"model__sample_weight": weights},
        )
        fitted = runner.run()["model"]
        assert fitted.named_steps["model"].fit_kwargs_["sample_weight"] is weights

    def test_runs_a_pipeline(self, frames):
        pipe = Pipeline(
            [("scale", StandardScaler()), ("model", RegularisedLogitClassifier())]
        ).set_output(transform="pandas")
        runner = ModelRunner.from_frames(
            frames["train"], frames["test"], FEATURES, TARGET, pipe
        )
        pred = runner.run()["pred_test"]
        assert pred.shape == (len(frames["test"]),)
        assert np.all((pred >= 0) & (pred <= 1))

    def test_regressor_uses_predict(self):
        X, y = make_regression(n_samples=300, n_features=3, random_state=0)
        runner = ModelRunner(LinearRegression(), X[:200], y[:200], X[200:], y[200:])
        result = runner.run()
        np.testing.assert_array_equal(
            result["pred_test"], result["model"].predict(X[200:])
        )


# ----------------------------------------------------------------------------
# run() with a hyperparameter search
# ----------------------------------------------------------------------------
class TestRunWithSearch:
    """ModelRunner accepts an unfitted RandomizedSearchCV as its model: run() fits
    the search, and predictions come from the refitted best estimator."""

    @pytest.fixture
    def search(self, make_lgbm) -> RandomizedSearchCV:
        return RandomizedSearchCV(
            make_lgbm(),
            param_distributions={
                "num_leaves": [3, 7, 15],
                "learning_rate": [0.05, 0.1],
            },
            n_iter=3,
            cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=0),
            scoring="roc_auc",
            random_state=0,
        )

    @pytest.fixture
    def search_runner(self, frames, search) -> ModelRunner:
        return ModelRunner.from_frames(
            frames["train"],
            frames["test"],
            FEATURES,
            TARGET,
            search,
            input_holdout_data=frames["holdout"],
        )

    def test_returns_a_fitted_search(self, search_runner):
        fitted = search_runner.run()["model"]
        assert isinstance(fitted, RandomizedSearchCV)
        assert len(fitted.cv_results_["params"]) == 3
        assert isinstance(fitted.best_estimator_, LightGBMBinaryClassifier)
        assert hasattr(fitted.best_estimator_, "trained_model_")

    def test_predictions_come_from_the_best_estimator(self, search_runner):
        result = search_runner.run()
        best = result["model"].best_estimator_
        for name in ["train", "test", "holdout"]:
            expected = best.predict_proba(result[f"X_{name}"])[:, 1]
            np.testing.assert_array_equal(result[f"pred_{name}"], expected)

    def test_leaves_the_search_unfitted(self, search_runner, search):
        search_runner.run()
        assert search_runner.model is search
        assert not hasattr(search, "best_estimator_")

    def test_seeded_search_is_reproducible(self, search_runner):
        first, second = search_runner.run(), search_runner.run()
        assert first["model"].best_params_ == second["model"].best_params_
        np.testing.assert_array_equal(first["pred_test"], second["pred_test"])

    def test_fit_params_reach_the_best_estimator(self, frames):
        weights = np.ones(len(frames["train"]))
        search = RandomizedSearchCV(
            RecordingClassifier(),
            param_distributions={},
            n_iter=1,
            cv=2,
            scoring="roc_auc",
        )
        runner = ModelRunner.from_frames(
            frames["train"],
            frames["test"],
            FEATURES,
            TARGET,
            search,
            fit_params={"sample_weight": weights},
        )
        best = runner.run()["model"].best_estimator_
        np.testing.assert_array_equal(best.fit_kwargs_["sample_weight"], weights)
