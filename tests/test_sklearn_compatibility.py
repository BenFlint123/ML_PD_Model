import pytest
from sklearn.utils import get_tags
from sklearn.utils.estimator_checks import parametrize_with_checks

from lib.model_development import LightGBMBinaryClassifier, RegularisedLogitClassifier


@parametrize_with_checks([LightGBMBinaryClassifier(), RegularisedLogitClassifier()])
def test_sklearn_compatibility(estimator, check):
    check(estimator)


@pytest.mark.parametrize(
    "estimator, allow_nan",
    [
        pytest.param(LightGBMBinaryClassifier(), True, id="lightgbm"),
        pytest.param(RegularisedLogitClassifier(), False, id="glm"),
    ],
)
def test_tags(estimator, allow_nan):
    # Expected values are written out because validation, the NaN contract tests and
    # sklearn's checks all read the tags, so none of them would notice a wrong one.
    tags = get_tags(estimator)
    assert tags.input_tags.allow_nan is allow_nan
    assert tags.classifier_tags.multi_class is False
