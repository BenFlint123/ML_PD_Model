from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Self, override

import lightgbm as lgbm
import numpy as np
import numpy.typing as npt
import pandas as pd
import statsmodels.api as sm
from sklearn.base import BaseEstimator, ClassifierMixin, clone, is_classifier
from sklearn.pipeline import Pipeline
from sklearn.utils import Tags, check_consistent_length
from sklearn.utils.multiclass import type_of_target
from sklearn.utils.validation import (
    check_is_fitted,
    column_or_1d,
    validate_data,
)


type FeatureMatrix = pd.DataFrame | npt.NDArray[Any]


@dataclass
class ModelRunner:
    """Fit a model on training data and predict on train, test and (optionally)
    holdout data, returning everything needed to evaluate and compare models.

    Works with any sklearn-compatible estimator: this project's classifiers, sklearn
    models, or a Pipeline ending in either. Classifiers are scored with
    predict_proba(X)[:, 1] (P(classes_[1]), i.e. the PD for a 0/1 default flag);
    anything else with predict(X).

    The model you pass in is never modified: run() fits a fresh clone each time, so
    a runner can be run repeatedly and the same model object reused elsewhere.

    Build it from pre-split data with ModelRunner(...), or from full DataFrames
    with ModelRunner.from_frames(...).

    Attributes:
        model: unfitted estimator or Pipeline. Set hyperparameters on the model
            itself, not in fit_params.
        X_train, y_train, X_test, y_test: modelling data. y is flattened to 1-D.
        X_holdout, y_holdout: optional out-of-time / holdout sample. Give both or
            neither.
        fit_params: extra arguments for fit(), such as sample weights. For a
            Pipeline, prefix them with the step name (e.g. "model__sample_weight").
            SKlearn pipelines split at the double underscore so only sample_weigth would
            be passed as a fit param to the model.

    run() returns a dict with keys:
        "model": the fitted clone.
        "X_train", "y_train", "pred_train": training data and predictions.
        "X_test", "y_test", "pred_test": test data and predictions.
        "X_holdout", "y_holdout", "pred_holdout": only when holdout data is given.
    """

    model: StatisticalModel | Pipeline | BaseEstimator
    X_train: FeatureMatrix
    y_train: pd.Series | npt.NDArray[Any]
    X_test: FeatureMatrix
    y_test: pd.Series | npt.NDArray[Any]
    X_holdout: FeatureMatrix | None = None
    y_holdout: pd.Series | npt.NDArray[Any] | None = None
    fit_params: dict = field(default_factory=dict)

    def __post_init__(self):
        self.y_train = column_or_1d(
            self.y_train
        )  # Use sklearn helper to make sure y has right shape
        check_consistent_length(self.X_train, self.y_train)
        self.y_test = column_or_1d(
            self.y_test
        )  # Use sklearn helper to make sure y has right shape
        check_consistent_length(self.X_test, self.y_test)

        if (self.X_holdout is None) != (self.y_holdout is None):
            raise ValueError("Provide both X_holdout and y_holdout, or neither.")
        if self.y_holdout is not None:
            self.y_holdout = column_or_1d(self.y_holdout)
            check_consistent_length(self.X_holdout, self.y_holdout)

    @classmethod
    def from_frames(
        cls,
        input_train_data: pd.DataFrame,
        input_test_data: pd.DataFrame,
        independent_variables: list[str],
        target_variable: str,
        model: StatisticalModel | Pipeline | BaseEstimator,
        fit_params: dict | None = None,
        input_holdout_data: pd.DataFrame | None = None,
    ) -> Self:
        """Build a runner from full DataFrames that contain features and target.

        Selects independent_variables as X and target_variable as y from each frame.
        """
        X_train = input_train_data[independent_variables].copy()
        y_train = input_train_data[target_variable].to_numpy()

        X_test = input_test_data[independent_variables].copy()
        y_test = input_test_data[target_variable].to_numpy()

        X_holdout = None
        y_holdout = None
        if input_holdout_data is not None:
            X_holdout = input_holdout_data[independent_variables].copy()
            y_holdout = input_holdout_data[target_variable].to_numpy()
        return cls(
            model,
            X_train,
            y_train,
            X_test,
            y_test,
            X_holdout,
            y_holdout,
            fit_params=fit_params or {},
        )

    def _predict(self, model, X) -> npt.NDArray[Any]:
        """P(classes_[1]) for classifiers, predict(X) for anything else."""
        if is_classifier(model):
            # NB: return full matrix for multiclass classifier.
            return model.predict_proba(X)[:, 1]
        return model.predict(X)

    def run(self) -> dict[str, Any]:
        """fit a clone of the model and return the results dict."""
        fitted = clone(self.model).fit(self.X_train, self.y_train, **self.fit_params)
        return_dict = {
            "model": fitted,
            "X_train": self.X_train,
            "y_train": self.y_train,
            "pred_train": self._predict(fitted, self.X_train),
            "X_test": self.X_test,
            "y_test": self.y_test,
            "pred_test": self._predict(fitted, self.X_test),
        }

        if self.X_holdout is not None:
            return_dict["X_holdout"] = self.X_holdout
            return_dict["y_holdout"] = self.y_holdout
            return_dict["pred_holdout"] = self._predict(fitted, self.X_holdout)

        return return_dict


class StatisticalModel(BaseEstimator, ABC):
    """This class defines the base contract for either classifier or regressor models in
    SKLearn.

    The universal contract is:
       - child classes must implement a fit method that returns self
       - child classes must implement a predict method that takes X as its only argument
       - fitted attributes should end in _ (e.g., n_features_in_, feature_names_in_)
       - constructors should perform no function other than storing their arguments
       - subclasses should add the appropriate mixin class (e.g., ClassifierMixin or
       RegressorMixin) before StatisticalModel

    Fitted attributes (set in fit by _check_X / _check_X_y with reset=True):
        n_features_in_: number of columns in X at fit time.
        feature_names_in_: column names of X at fit time. Only set when X is a DataFrame.
    """

    n_features_in_: int
    feature_names_in_: npt.NDArray[np.object_]

    @abstractmethod
    def fit(
        self,
        X: FeatureMatrix,
        y: pd.Series | npt.NDArray[Any],
        **fit_kwargs,
    ) -> Self:
        """Fits model based on X and y training data. X must be 2-D feature matrix and
        y must be a column-like set of training labels"""
        ...

    @abstractmethod
    def predict(self, X: FeatureMatrix) -> npt.NDArray[Any]:
        """Predictions for each row of X shape (n_samples,)."""
        ...

    def _check_X(
        self,
        X: FeatureMatrix,
        *,
        reset: bool,
    ) -> npt.NDArray[Any]:
        """Validate X for prediction or fitting, following sklearn's conventions.

        Whether missing values are accepted depends on the model's sklearn tags.

        Args:
            X (FeatureMatrix): feature matrix (n_samples, n_features)
            reset (bool): True (fit) records n_features_in_ and feature_names_in_.
            False (predict) checks that the model is fitted and that X matches the
            columns seen in fit.

        Raises:
            NotFittedError: If reset is False and the model has not been fitted.
            ValueError: If X is not 2-dimensional, contains values the model can't
            handle, or doesn't match the columns seen in fit.

        Returns:
            npt.NDArray[Any]: validated X. Column names are not kept on the array; use
            feature_names_in_.
        """
        # Get tags to pass as validation kwargs
        input_tags = self.__sklearn_tags__().input_tags

        # Need to check if fitted when running predict methods. Not necessary for fit
        if not reset:
            check_is_fitted(self)

        return validate_data(
            self,
            X,
            reset=reset,
            accept_sparse=input_tags.sparse,
            ensure_all_finite=not input_tags.allow_nan,
        )

    def _check_X_y(
        self,
        X: FeatureMatrix,
        y: pd.Series | npt.NDArray[Any],
        *,
        reset: bool,
    ) -> tuple[npt.NDArray[Any], npt.NDArray[Any]]:
        """Validate X and y together, following sklearn's conventions.

        Does the same checks on X as _check_X, and also checks y against it.

        Args:
            X (FeatureMatrix): feature matrix (n_samples, n_features)
            y (pd.Series | npt.NDArray[Any]): target, one value per row of X. A single
            column is flattened to 1-D.
            reset (bool): True (fit) records n_features_in_ and feature_names_in_.
            False checks that the model is fitted and that X matches the columns seen
            in fit.

        Raises:
            NotFittedError: If reset is False and the model has not been fitted.
            ValueError: If X fails the checks in _check_X, y is not 1-dimensional or
            contains NaN, or X and y have different lengths.

        Returns:
            tuple[npt.NDArray[Any], npt.NDArray[Any]]: validated X and 1-D y
        """
        # Get tags to pass as validation kwargs
        input_tags = self.__sklearn_tags__().input_tags

        # Need to check if fitted when running predict methods. Not necessary for fit
        if not reset:
            check_is_fitted(self)

        return validate_data(
            self,
            X,
            y,
            reset=reset,
            accept_sparse=input_tags.sparse,
            ensure_all_finite=not input_tags.allow_nan,
        )


class BinaryClassifier(ClassifierMixin, StatisticalModel):
    """This class defines the base contract that all binary classifiers must meet in
    order to be compatible with SKLearn pipelines.

        Required attributes:
        classes_: y labels, sorted, with the positive class being classes_[1]

        Methods:
            fit -> to train the model on X and y training sets
            predict -> given a set of dependent variables X, predicts classification
            using a 0.5 cutoff. To vary cutoff, use sklearn FixedThresholdClassifier or
             TunedThresholdClassifier object.
            predict_proba -> given a set of dependent variables X, provides probability
            of being in either class
        Methods inherited from base / mixin classes:
            get_params / set_params -> model params getter/setter should work without
            overriding by providing arguments from constructor. Hence why constructor
            is at child class level and not ABC level.
            score(X, y) -> This is the method to score the model For classifiers,
            typically this is accuracy. Can inherit this from the classifier base class.
        Abstract methods:
            _fit_backend -> returns a fitted instance of the chosen estimator
            _predict_backend -> For each row of X, provides P(y == self.classes_[1])
        Optional hooks:
            _prepare_X_for_backend -> converts validated X to the format the backend
            needs. Used by both fit and predict_proba. Returns X unchanged by default.
    """

    def __sklearn_tags__(self) -> Tags:
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = False
        return tags

    def fit(
        self,
        X: FeatureMatrix,
        y: pd.Series | npt.NDArray[Any],
        **fit_kwargs,
    ) -> Self:
        # Validate X and y and convert them to arrays, following sklearn's API.
        # NB: this also sets self.n_features_in_ and self.feature_names_in_.
        # If the backend needs X in a different format, override
        # _prepare_X_for_backend.
        X, y = self._check_X_y(X, y, reset=True)

        if pd.isna(y).any():
            raise ValueError(
                "Binary classifier target contains missing values. "
                "Remove unlabelled rows before fitting."
            )
        # raise_unknown=True makes sklearn raise if it can't tell what type y is, e.g.
        # numbers stored with 'object' dtype.
        y_type: str = type_of_target(y, input_name="y", raise_unknown=True)
        if y_type != "binary":
            raise ValueError(
                f"Given classifier target has type: {y_type}. "
                f"Only binary classification is supported."
            )
        # NB: Keep self.classes_ name to stay consistent with sklearn model API
        self.classes_, y = np.unique(y, return_inverse=True)
        if len(self.classes_) != 2:
            raise ValueError(
                "Given classifier target contains only 1 class. Expected 2 classes."
            )

        X = self._prepare_X_for_backend(X)
        self.trained_model_ = self._fit_backend(X, y, **fit_kwargs)
        return self

    def _prepare_X_for_backend(self, X: npt.NDArray[Any]) -> FeatureMatrix:
        """Convert the sklearn compatible X to the format required by the backend

        Note:
            This default version defined in the base class leaves X unchanged as a
            2-dimensional numpy array. This should be overridden by child classes if
            their fit or predict backends require X in a different format (e.g., with
            feature names, with an intercept column, as a tensor, etc.).
        """
        return X

    @abstractmethod
    def _fit_backend(
        self,
        X: FeatureMatrix,
        y: npt.NDArray[np.intp],
        **fit_kwargs: Any,
    ) -> Any:
        """Fit the backend and return the fitted backend object.

        y has already been encoded by fit() as 0/1 integers (1 = classes_[1]).
        """
        ...

    def predict_proba(self, X: FeatureMatrix) -> npt.NDArray[np.float64]:
        """Class probabilities, shape (n_samples, 2), columns ordered as self.classes_."""
        X = self._check_X(X, reset=False)
        X = self._prepare_X_for_backend(X)
        p = self._predict_backend(X)
        return np.column_stack([1 - p, p])

    def predict(self, X: FeatureMatrix) -> npt.NDArray[Any]:
        """Assigns rows of X to a class using class probabilities and a 0.5 cutoff."""
        proba = self.predict_proba(X)
        return self.classes_[(proba[:, 1] >= 0.5).astype(int)]

    @abstractmethod
    def _predict_backend(self, X: FeatureMatrix) -> npt.NDArray[np.float64]:
        """P(y == self.classes_[1]) for each row of X, shape (n_samples,)."""
        ...


class LightGBMBinaryClassifier(BinaryClassifier):
    """Gradient boosted trees (LightGBM's LGBMClassifier), wrapped as an sklearn
    classifier.

    Picks up non-linear effects and interactions without feature engineering, but gives
    no coefficients or p-values. Features don't need scaling, and missing values in X
    are handled natively.

    Hyperparameters:
        The ones most often tuned are named arguments. Any other LGBMClassifier
        argument goes in lgbm_params. Entries in lgbm_params can't be tuned one by one
        in a grid search; to tune one, make it a named argument.

        Aliases: many LightGBM parameters have several names, e.g. subsample is
        also bagging_fraction, and colsample_bytree is also feature_fraction. fit()
        only catches an argument set twice under the same name. If lgbm_params uses
        an alias of a named argument, both values reach LightGBM, which warns and
        keeps one of them. Before adding a key to lgbm_params, check it isn't an
        alias of a named argument in the LightGBM parameters documentation:
        https://lightgbm.readthedocs.io/en/latest/Parameters.html

    Extra arguments to fit() are passed to LGBMClassifier.fit(), e.g. sample_weight,
    eval_set or categorical_feature. They are passed as they are: the y in eval_set is
    not encoded, so it must already be 0/1. X is converted to a numeric array first, so
    pandas category columns are only treated as categorical if they are numeric and
    listed in categorical_feature.

    Fitted attributes:
        trained_model_: the fitted LGBMClassifier, e.g. for feature_importances_ or
            lightgbm.plot_importance(model.trained_model_).
        classes_, n_features_in_, feature_names_in_: as for every BinaryClassifier.

    Example:
        >>> model = LightGBMBinaryClassifier(
        ...     learning_rate=0.05, random_state=42, lgbm_params={"verbose": -1}
        ... )
        >>> model.fit(X_train, y_train).predict_proba(X_test)[:, 1]   # PDs
    """

    trained_model_: lgbm.LGBMClassifier

    def __init__(
        self,
        num_leaves: int | None = None,
        max_depth: int | None = None,
        learning_rate: float | None = None,
        n_estimators: int | None = None,
        random_state: int | None = None,
        min_child_samples: int | None = None,
        reg_alpha: float | None = None,
        reg_lambda: float | None = None,
        colsample_bytree: float | None = None,
        subsample: float | None = None,
        subsample_freq: int | None = None,
        lgbm_params: dict | None = None,
    ):
        """Store the hyperparameters. Nothing is validated or built until fit().

        None means "use LightGBM's default", shown in brackets (as of LightGBM 4.7).

        Args:
            num_leaves (int | None, optional): Maximum leaves per tree, the main
            control on model complexity. (31)
            max_depth (int | None, optional): Maximum tree depth; -1 is no limit. (-1)
            learning_rate (float | None, optional): How much each tree contributes.
            Lower values usually need more trees. (0.1)
            n_estimators (int | None, optional): Number of trees. (100)
            random_state (int | None, optional): Seed. Set it for reproducible results
            when sampling rows or features.
            min_child_samples (int | None, optional): Minimum rows per leaf. Raise it
            to reduce overfitting, especially when defaults are rare. (20)
            reg_alpha (float | None, optional): L1 penalty on the leaf values. (0.0)
            reg_lambda (float | None, optional): L2 penalty on the leaf values. (0.0)
            colsample_bytree (float | None, optional): Fraction of features sampled
            for each tree. (1.0)
            subsample (float | None, optional): Fraction of rows sampled for each
            tree. Only used when subsample_freq > 0. (1.0)
            subsample_freq (int | None, optional): Resample the rows every k trees;
            0 turns row sampling off. (0)
            lgbm_params (dict | None, optional): Any other LGBMClassifier arguments,
            e.g. {"verbose": -1, "n_jobs": 1}. Setting an argument both here and by
            name raises an error in fit(), but only under the same name: an alias
            (e.g. "bagging_fraction" for subsample) is not caught. See the class
            docstring.
        """
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.min_child_samples = min_child_samples
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.colsample_bytree = colsample_bytree
        self.subsample = subsample
        self.subsample_freq = subsample_freq
        self.lgbm_params = lgbm_params

    def __sklearn_tags__(self) -> Tags:
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags

    def _get_named_and_extra_params(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """Return the named hyperparameters that were set, and lgbm_params.

        Note: Some arguments are explicitly named in the constructor to allow
        hyperparameter tuning. Only named arguments can be tuned. Didn't want to name
        all possible backend arguments when not all will be tuned, hence use of the
        lgbm_params dict.

        Relies on every constructor argument except lgbm_params having the same name
        as the LGBMClassifier argument it sets.

        Raises:
            ValueError: if a hyperparameter is set both by name and in lgbm_params.
        """
        params = self.get_params(deep=False)
        extra = params.pop("lgbm_params") or {}
        # Leave out unset arguments so that LightGBM applies its own defaults
        named = {k: v for k, v in params.items() if v is not None}

        clash = named.keys() & extra.keys()
        if clash:
            raise ValueError(
                f"Set {sorted(clash)} either as named arguments or in "
                f"lgbm_params, not both."
            )
        return named, extra

    def _fit_backend(
        self,
        X: FeatureMatrix,
        y: npt.NDArray[np.intp],
        **fit_kwargs,
    ) -> lgbm.LGBMClassifier:
        named, extra = self._get_named_and_extra_params()
        est = lgbm.LGBMClassifier(**named, **extra)

        return est.fit(X, y, **fit_kwargs)

    def _predict_backend(
        self,
        X: FeatureMatrix,
    ) -> npt.NDArray[np.float64]:
        return self.trained_model_.predict_proba(X)[:, 1]

    @override
    def _prepare_X_for_backend(self, X: npt.NDArray[Any]) -> FeatureMatrix:
        """Restore the column names, so that LightGBM's importances and plots use them.

        Without names (NumPy input to fit), X is returned unchanged.
        """
        if hasattr(self, "feature_names_in_"):
            return pd.DataFrame(X, columns=self.feature_names_in_)
        return X


class RegularisedLogitClassifier(BinaryClassifier):
    """Logistic regression (statsmodels GLM, Binomial family, logit link) with optional
    lasso, ridge or elastic net regularisation, wrapped as an sklearn classifier.

    Interpretable: unlike sklearn's LogisticRegression, an unpenalised fit gives
    standard errors, p-values and a full summary().

    Model:
        alpha == 0: maximum likelihood via GLM.fit(), with full inference.
        alpha > 0: GLM.fit_regularized(method="elastic_net") minimising
            -loglike / n + alpha * sum_j w_j * [(1 - l1_wt) / 2 * b_j**2
                                                + l1_wt * |b_j|]
            where w_j comes from penalty_weights (default 1) and the intercept is
            never penalised. Returns coefficients only, no standard errors.

    alpha is per observation (the log-likelihood is averaged), so useful values do
    not grow with the training size. With lasso every feature is dropped above
    alpha_max = max_j |x_j . (y - mean(y))| / n for standardised X; search a
    log-spaced grid below that. Penalties depend on feature scale, so put a
    StandardScaler before this step in the Pipeline, and call
    .set_output(transform="pandas") on it if you use penalty_weights.

    Variable selection workflow:
        1. Select variables with alpha > 0 (lasso or elastic net), using
           penalty_weights={name: 0.0} to force in required variables.
        2. Get inference on the selected set, either with refit=True or by refitting
           those columns with alpha=0. Post-selection p-values are optimistic.
        3. Inspect the fitted backend: model.trained_model_.summary() (or, in a
           Pipeline, pipe.named_steps["model"].trained_model_.summary()).

    Fitted attributes:
        trained_model_: the statsmodels results object. GLMResults when alpha == 0
            or refit=True, RegularizedResults otherwise (.params only).
        classes_, n_features_in_, feature_names_in_: as for every BinaryClassifier.

    Example:
        >>> pipe = Pipeline([
        ...     ("scale", StandardScaler()),
        ...     ("model", RegularisedLogitClassifier(alpha=0.01, l1_wt=1.0)),
        ... ]).set_output(transform="pandas")
        >>> pipe.fit(X_train, y_train).predict_proba(X_test)[:, 1]   # PDs
    """

    def __init__(
        self,
        alpha: float = 0.0,
        l1_wt: float = 1.0,
        penalty_weights: dict[str, float] | None = None,
        maxiter: int = 100,
        fit_intercept: bool = True,
        refit: bool = False,
    ):
        """Store the hyperparameters. Nothing is validated or built until fit().

        Args:
            alpha (float, optional): Overall regularisation strength, >= 0. 0 means
            unpenalised (full inference); > 0 means elastic net. Per observation, so
            typical values are about 1e-4 to 1e-1 on standardised features.
            Defaults to 0.0.
            l1_wt (float, optional): Mix of the penalty, in [0, 1]. 1 is lasso
            (selects variables), 0 is ridge (shrinks without zeroing), in between is
            elastic net. Lower values need a larger alpha to drop features.
            Defaults to 1.0.
            penalty_weights (dict[str, float] | None, optional): Per-feature
            multiplier on alpha, keyed by feature name (so X must be a DataFrame).
            0 forces the feature in unpenalised, 1 is the normal penalty, > 1
            penalises it more. Unlisted features get 1. Ignored when alpha == 0.
            Defaults to None (every feature weighted 1).
            maxiter (int, optional): Maximum optimiser iterations, used by both the
             unpenalised fit (IRLS) and the penalised fit (coordinate descent).
             Defaults to 100.
            fit_intercept (bool, optional): Add an unpenalised intercept column to the
            design matrix. Defaults to True.
            refit (bool, optional): Post-lasso. After the penalised fit, refit the
            features with non-zero coefficients without a penalty, giving standard
            errors and summary() for them (dropped features keep coefficient 0). The
            p-values ignore the selection step, so they are optimistic. Note the
            refitted params are a plain array without feature names. Ignored when
            alpha == 0. Defaults to False.
        """
        self.fit_intercept = fit_intercept
        self.alpha = alpha
        self.l1_wt = l1_wt
        self.penalty_weights = penalty_weights
        self.maxiter = maxiter
        self.refit = refit

    def _validate_penalty_weights(self) -> None:
        """Check penalty_weights against the features seen in fit.

        Must run after _check_X_y(reset=True), which sets feature_names_in_.

        Raises:
            ValueError: if weights are given but X had no feature names (NumPy input),
                if a weight names a feature not seen in fit, or if a weight is
                negative or not finite.
        """
        if self.penalty_weights is None:
            return
        if not hasattr(self, "feature_names_in_"):
            raise ValueError(
                "penalty_weights are matched to features by name, so X must be a "
                "DataFrame. In a Pipeline, use .set_output(transform='pandas') to "
                "keep column names."
            )
        unknown = set(self.penalty_weights) - set(self.feature_names_in_)
        if unknown:
            raise ValueError(
                f"penalty_weights names features not seen in fit: {sorted(unknown)}."
            )
        invalid = {
            name: weight
            for name, weight in self.penalty_weights.items()
            if not (np.isfinite(weight) and weight >= 0)
        }
        if invalid:
            raise ValueError(
                f"penalty_weights must be finite and >= 0. Invalid: {invalid}."
            )

    def _penalty(self, n_design_columns: int) -> npt.NDArray[np.float64]:
        """Per-column penalty for the design matrix: alpha * feature weight.

        Features not named in penalty_weights get weight 1. The intercept (column 0
        of the design matrix when fit_intercept=True) is never penalised. Assumes
        _validate_penalty_weights has already run.
        """
        if self.penalty_weights is None:
            weights = np.ones(self.n_features_in_, dtype=np.float64)
        else:
            weights = np.array(
                [
                    self.penalty_weights.get(name, 1.0)
                    for name in self.feature_names_in_
                ],
                dtype=np.float64,
            )
        if self.fit_intercept:
            # If an intercept is included, it should not be penalised
            # Penalty is included to reduce the parameters such that only predictive
            # features make it into the model. This does not apply to the offset term
            # where you simply want the 'correct' offset and you don't care about its
            # size. If you want to centre the distribution around 0, offset should be
            # set to False.
            weights = np.concatenate([[0.0], weights])
        if len(weights) != n_design_columns:
            raise ValueError(
                f"Penalty vector has {len(weights)} entries but the design matrix "
                f"has {n_design_columns} columns."
            )
        return self.alpha * weights

    def _fit_backend(
        self,
        X: FeatureMatrix,
        y: npt.NDArray[np.intp],
        **fit_kwargs: Any,
    ) -> Any:
        """Fit the GLM and return its statsmodels results object.

        Returns GLMResults when alpha == 0 or refit=True (full inference: .summary(),
        .bse) and RegularizedResults otherwise (.params only).

        Every hyperparameter is a constructor argument and is passed to statsmodels
        explicitly below, so fit() takes no extra arguments.
        """
        if fit_kwargs:
            raise TypeError(
                f"{type(self).__name__}.fit() got unexpected arguments "
                f"{sorted(fit_kwargs)}. Set hyperparameters in the constructor "
                f"or with set_params()."
            )
        if self.alpha < 0:
            raise ValueError(
                f"Regularisation strength alpha must be a non-negative number. "
                f"Current value {self.alpha}"
            )
        if self.l1_wt < 0 or self.l1_wt > 1:
            raise ValueError(
                f"l1_wt must be between 0 and 1. Current value: {self.l1_wt}"
            )
        self._validate_penalty_weights()

        model = sm.GLM(y, X, family=sm.families.Binomial(), missing="raise")
        if self.alpha == 0:
            return model.fit(maxiter=self.maxiter)
        return model.fit_regularized(
            method="elastic_net",
            alpha=self._penalty(X.shape[1]),
            L1_wt=self.l1_wt,
            maxiter=self.maxiter,
            refit=self.refit,
        )

    def _predict_backend(
        self,
        X: FeatureMatrix,
    ) -> npt.NDArray[np.float64]:
        return np.asarray(
            self.trained_model_.predict(X),
            dtype=np.float64,
        )

    @override
    def _prepare_X_for_backend(self, X: npt.NDArray[Any]) -> FeatureMatrix:
        if hasattr(self, "feature_names_in_"):
            X = pd.DataFrame(X, columns=self.feature_names_in_)
        if self.fit_intercept:
            return sm.add_constant(X, has_constant="add")
        return X


def main():
    pass


if __name__ == "__main__":
    main()
