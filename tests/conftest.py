"""Pytest configuration and shared fixtures.

Do NOT manipulate sys.path here. `lib` is discoverable because `uv sync` installs it
editable into the active venv.

Shared fixtures:
    X_y, X, y: a small synthetic, imbalanced binary problem (never data/).
    make_classifier: a factory parametrised over every classifier in CLASSIFIERS,
        so any test that uses it runs once per model. Add new models to CLASSIFIERS
        to put them through the contract suite in test_classifier_contract.py.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from lib.model_development import (
    BinaryClassifier,
    LightGBMBinaryClassifier,
    RegularisedLogitClassifier,
)


ClassifierFactory = Callable[..., BinaryClassifier]

# Fast, quiet, deterministic default settings for each concrete classifier.
CLASSIFIERS: dict[str, tuple[type[BinaryClassifier], dict[str, Any]]] = {
    "lightgbm": (
        LightGBMBinaryClassifier,
        {
            "n_estimators": 20,
            "num_leaves": 7,
            "random_state": 0,
            "lgbm_params": {"verbose": -1},
        },
    ),
    "glm": (RegularisedLogitClassifier, {}),
    "glm-elastic-net": (RegularisedLogitClassifier, {"alpha": 0.01, "l1_wt": 0.5}),
}


def _factory(cls: type[BinaryClassifier], defaults: dict[str, Any]):
    def make(**overrides: Any) -> BinaryClassifier:
        return cls(**{**defaults, **overrides})

    return make


@pytest.fixture
def X_y() -> tuple[pd.DataFrame, np.ndarray]:
    """Imbalanced binary problem, roughly the Taiwan default rate."""
    X, y = make_classification(
        n_samples=300,
        n_features=5,
        n_informative=3,
        n_redundant=0,
        weights=[0.78],
        random_state=0,
    )
    return pd.DataFrame(X, columns=[f"x{i}" for i in range(5)]), y


@pytest.fixture
def X(X_y) -> pd.DataFrame:
    return X_y[0]


@pytest.fixture
def y(X_y) -> np.ndarray:
    return X_y[1]


@pytest.fixture(params=list(CLASSIFIERS))
def make_classifier(request) -> ClassifierFactory:
    """Factory for each classifier; keyword overrides replace its default settings."""
    cls, defaults = CLASSIFIERS[request.param]
    return _factory(cls, defaults)


@pytest.fixture
def make_lgbm() -> ClassifierFactory:
    return _factory(*CLASSIFIERS["lightgbm"])


@pytest.fixture
def make_glm() -> ClassifierFactory:
    return _factory(*CLASSIFIERS["glm"])
