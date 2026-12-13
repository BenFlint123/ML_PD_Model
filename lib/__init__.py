"""lib — reusable modelling code for the ML_PD_Model project.

Modules:
    model_development: ``StatisticalModel`` base classes and model implementations
        (e.g. ``LightGbmBinaryClassifier``, ``RegularisedLogitClassifier``) sharing a
        common interface which is compliant to SKLearn pipelines, so challenger models using different backends
        can be run / compared using a consistent orchestration layer. ``ModelRunner``
        implements one of these orchestration layers, implementing a consistent way of
        training on train, test and holdout data.
"""
