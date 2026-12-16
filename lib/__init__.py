"""lib — reusable modelling code for the ML_PD_Model project.

Modules:
    model_development: sklearn-compatible model classes and a runner to compare them.
        - ``StatisticalModel`` / ``BinaryClassifier``: abstract base classes that fix
          one contract (fit / predict / predict_proba) across very different
          backends, so every model works in sklearn Pipelines, cross-validation and
          grid search.
        - ``RegularisedLogitClassifier``: statsmodels GLM logistic regression with
          optional lasso / ridge / elastic net. Gives coefficients and, when
          unpenalised, standard errors and p-values.
        - ``LightGBMBinaryClassifier``: LightGBM gradient boosted trees.
        - ``ModelRunner``: fits any estimator or Pipeline on train data and
          predicts on train, test and an optional hold-out sample, so models are
          compared on an equal footing.
"""
