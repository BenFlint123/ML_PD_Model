import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

# from sklearn.utils.estimator_checks import check_estimators_unfitted
from sklearn.utils.validation import validate_data

from lib.model_development import LightGBMBinaryClassifier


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


def main():
    # estimators = {
    #     "LightGBM estimator": LightGBMBinaryClassifier(),
    #     "RegLog estimator": RegularisedLogitClassifier(),
    # }
    # for name, est in estimators.items():
    #     check_estimators_unfitted(name, est)

    X, y = X_y()
    print(X["x0"])
    validate_data(LightGBMBinaryClassifier(), X["x0"])


if __name__ == "__main__":
    main()
