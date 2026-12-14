# Model contract: design notes

Working notes for the `refactor/sklearn_builders` branch.

## Original note (from `lib/model_development.py`, Nov 2026)

> OK, Next steps when I have internet. We need to complete _predict_backend for LGBM class
> and then build predict and predict_proba in our binary classifier class. This should
> leverage the predict_backend so shouldn't introduce more args or kwargs. Lookup the
> documentation for the LGBM implementation and see what methods they provide for fitting
> and predicting.
>
> The construction of the model still needs a bit more thought. Do we actually need to
> build self.model before we call fit? I think we do because some models will need to have
> quite a lot of building before fit is called (e.g., a pytorch neural network). Need to
> discuss with Claude whether we can have any of this in the constructor. I think we
> should be able to. I don't see any problems with that. We can then raise errors there if
> there are any required arguments a particular backend needs.

## How each point was resolved

**`predict` / `predict_proba` take only `X`.**
- The base class implements both on top of `_predict_backend(X)`. That method returns a 1-D NumPy array of P(class 1).
- `predict_proba` returns `[1 - p, p]`.
- `predict` thresholds at 0.5 and maps the result back through `classes_`.

**LightGBM's methods.**
- `LGBMClassifier.fit(X, y, sample_weight=..., eval_set=..., callbacks=..., ...)` returns the fitted classifier.
- `predict_proba(X)` returns an array of shape `(n, 2)`. Because `y` is encoded as 0/1 in the base `fit`, column 1 is P(`classes_[1]`).
- So `_predict_backend` is `self.trained_model_.predict_proba(X)[:, 1]`.

**Don't build the model in the constructor. Build it in `fit` (`_fit_backend`).**
- `get_params` reads the `__init__` signature. With `*args/**kwargs` it raises: "scikit-learn estimators should always specify their parameters in the signature of their __init__ (no varargs)". That breaks `clone`, `set_params`, Pipelines and grid search.
- `set_params` doesn't call `__init__` again, so a model built there would keep the old settings.
- PyTorch actually needs building in `fit`, because the input layer size depends on `X`. Heavy construction can live in a helper, e.g. `_build_network(n_features)`, called from `_fit_backend`.
- Validate required or invalid arguments at the start of `_fit_backend`, not in `__init__`. `set_params` skips the constructor, so checks there wouldn't run.

**Constructor rule (first version, replaced Dec 2026, see below).**
- **The backend is already an sklearn estimator** (LightGBM, `MLPClassifier`, XGBoost): take `estimator=<unfitted instance>`, and use `clone(self.estimator).fit(...)` in `_fit_backend`. Tune with `model__estimator__learning_rate`. No coupling to LightGBM's argument list.
- **It isn't** (statsmodels, PyMC, PyTorch): take named hyperparameters (`alpha`, `l1_wt`, `hidden_sizes`, `lr`, ...). The subclass *is* the sklearn wrapper for that backend.
- **Both:** `__init__` only stores its arguments, unchanged. Fitted things end in `_`.

**Class hierarchy (decided Dec 2026).**
- Keep `StatisticalModel(BaseEstimator, ABC)`, because a multiclass classifier and a regressor are planned follow-ups. It holds only what is true for every model type:
  - abstract `fit(X, y, **fit_kwargs) -> Self` and `predict(X)`
  - a concrete `_check_X(X, reset)`: rejects X that isn't 2-D, runs `validate_data(..., skip_check_array=True)`, and runs `check_is_fitted` first when `reset=False`.
- `BinaryClassifier(ClassifierMixin, StatisticalModel)` owns the concrete `fit`, `predict` and `predict_proba`, `classes_`, and the abstract hooks `_fit_backend` and `_predict_backend` (1-D P(`classes_[1]`)). `predict` calls `predict_proba`.
- The type mixin (`ClassifierMixin` / `RegressorMixin`) goes on the subclass, before `StatisticalModel`. It sets the sklearn tags: stratified CV, `score`, scorers and meta-estimator checks all depend on it.
- Don't build an intermediate `Classifier` layer or a template `fit` yet. Move shared code up when the regressor or multiclass model exists.
- An abstract class can only check that methods exist. Fitted attributes such as `classes_` are verified by `parametrize_with_checks`.

**Constructor rule, revised (Dec 2026).**
- Every backend takes **named hyperparameters**, which keeps the tuning paths the same across backends (`model__learning_rate`, `model__alpha`). The `estimator=` pattern is dropped.
- LightGBM: name the hyperparameters you'll tune (`num_leaves`, `max_depth`, `learning_rate`, `n_estimators`, `random_state`, `min_child_samples`, `reg_lambda`), each defaulting to `None`, which means "use LightGBM's default". Everything else goes in a catch-all **dict** argument, `lgbm_params=None`. It must be a dict, never `**kwargs`, because `get_params` rejects varargs.
- `_fit_backend` builds the backend from `self.get_params(deep=False)`: pop `lgbm_params`, drop the `None`s, raise on keys that are set both ways, then `LGBMClassifier(**named, **extra)`. This only works if every other constructor argument has exactly the same name as the `LGBMClassifier` argument.
- Keys inside `lgbm_params` can't be tuned individually. To tune one, promote it to a named argument.
- statsmodels (decided 10 Dec 2026, after briefly choosing `sm.Logit`): **`sm.GLM(family=Binomial())`** with `alpha=0.0`, `l1_wt=1.0` and `fit_intercept=True`.
  - `_design` uses `sm.add_constant(..., has_constant="add")`. Pass `missing="raise"`.
  - `alpha == 0` uses `.fit()`, which gives full inference and the same estimates as `sm.Logit`. Otherwise `.fit_regularized(method="elastic_net", alpha=penalty, L1_wt=l1_wt)`, with a penalty vector of 0 on the constant. That gives coefficients only.
  - GLM's `alpha` is per observation (mean log-likelihood), so grids look like `[1e-4, 1e-3, 1e-2]` and don't scale with n.
  - Workflow for the champion: use L1 or elastic net to choose variables, then refit the chosen variables with `alpha=0` for valid inference. p-values computed after L1 selection are over-optimistic anyway.
  - Checked against statsmodels 0.15 / sklearn 1.9:
    - Penalised fits match `LogisticRegression(l1_ratio=l1_wt, C=1/(n*alpha), solver="saga")` to about 1e-10 for lasso and elastic net, and about 6e-5 for ridge.
    - Don't pass `penalty=` to sklearn; it's deprecated from 1.8. Use `C=np.inf` for no penalty.
    - With a huge lasso penalty, `const` equals logit(mean y).
    - Perfect separation gives a `PerfectSeparationWarning`, not an error.
    - `missing="raise"` raises `MissingDataError`.
  - Why not sklearn `LogisticRegression` as the champion: it has no standard errors or p-values, and its default is an L2 penalty (`C=1.0`). It's fine as an extra challenger with no wrapper needed, so `ModelRunner` should accept any sklearn classifier.

## Progress and remaining work (as of 9 Dec 2026)

Done: Phase 1 (tidy-up), 2a (`StatisticalModel`), 2b (`BinaryClassifier`), 3 (`LightGBMBinaryClassifier` with named hyperparameters, behaviour checked).
Phase 4 tests are done. Phase 5 (`RegularisedLogitClassifier`: GLM Binomial, `alpha`/`l1_wt`/`penalty_weights`/`maxiter`/`fit_intercept`/`refit`) is done, as of 11 Dec 2026. Tests are split into `tests/conftest.py` (shared data plus the `CLASSIFIERS` registry), `test_classifier_contract.py` (runs every model), `test_lightgbm_classifier.py` and `test_glm_classifier.py`. To add a model, add it to `CLASSIFIERS` and give it its own test file.
Phase 6 (`ModelRunner`: a dataclass with `from_frames`; `run()` fits a clone and returns the old results keys) is done, as of 11 Dec 2026. `tests/test_model_runner.py` includes a baseline test, and the runner reproduces the old builder to 5.6e-17. The `baseline` fixture is now in `conftest.py`.

Loose ends: the LightGBM docstring (remove the template filler); optional `__init__` type hints; typos in the `BinaryClassifier` docstring.

4. **Tests** (`tests/test_model_development.py`, using small synthetic fixtures, never data/):
   - abstract classes can't be instantiated
   - errors: 1-D X; unfitted model; wrong number or names of columns; 1 or 3 classes; NaN in y; X/y length mismatch; a key set both as a named argument and in `lgbm_params`
   - `predict_proba` shape (n, 2) with rows summing to 1; string labels come back from `predict`
   - `get_params`, `clone`, and `set_params` / `GridSearchCV` inside a Pipeline; `lgbm_params` unchanged after fit
   - matches the old baseline with `random_state=42`
5. **`RegularisedLogitClassifier`** (statsmodels is already added). Use `sm.GLM(family=Binomial())` with `alpha`, `l1_wt` and `fit_intercept`; a `_design` helper using `has_constant="add"`; a penalty vector with 0 for the constant; `.fit()` when `alpha == 0`, otherwise `fit_regularized(method="elastic_net", L1_wt=l1_wt)`; `missing="raise"`; wrap predictions in `np.asarray`. Add tests, including one with a perfectly separating feature.
6. **`ModelRunner` rewrite:** a dataclass, a `from_frames` constructor, and `run()` that clones, fits and returns the same results-dict keys as the old builder. Type-hint the model as `StatisticalModel | Pipeline`. **Add a baseline test: `ModelRunner` on the baseline data must reproduce `pred_train` and `pred_test` (to 1e-12).**
7. **Update callers:** `lib/__init__.py`, `scripts/make_readme_figure.py`, notebooks 03 and 04, and the old tests.
8. **Finish:** add `__sklearn_tags__` (`multi_class=False` on `BinaryClassifier`, `allow_nan=True` on LightGBM) — done 14 Dec 2026, with `-> Tags` hints. Next, write `tests/test_sklearn_compatibility.py`: a tags test (every classifier has `classifier_tags.multi_class == False`; LightGBM has `input_tags.allow_nan == True`, the GLM `False`) alongside the `parametrize_with_checks` test. Run `parametrize_with_checks` (25 of 55 checks fail today) and fix the rest: sparse input, the "Unknown label type" error via `type_of_target`, the one-sample error message, and `np.ndim` on unusual array types. Then delete `tests/test_data/LGBM_baseline_results.xlsx` and the baseline tests in the last commit (the message should say what they proved), delete `lib/model_development_backup.py`, and open the PR `refactor: make model classes sklearn-compatible estimators`. **Squash-merge it**, so the spreadsheet never reaches main's history. delete the merged branches and `feat/challenger_logit`, and merge the Dependabot PRs.
