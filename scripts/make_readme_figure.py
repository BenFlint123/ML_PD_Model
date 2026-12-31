"""Regenerate the champion vs challenger ROC figure and metrics used in README.md.

Reads the train / test split written by notebook 02, scores both models with
5-fold stratified CV on the training set, refits them with the same settings as
notebooks 03 (champion) and 04 (challenger), prints the README results table and
writes ``docs/images/roc_comparison.png``.

Usage:
    uv run python scripts/make_readme_figure.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from config import CAT_VARS, DATA, NUM_VARS, RANDOM_SEED, ROOT
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from lib.model_development import (
    LightGBMBinaryClassifier,
    ModelRunner,
    RegularisedLogitClassifier,
)


OUTPUT = ROOT / "docs" / "images" / "roc_comparison.png"

# Selected in notebook 04 by a seeded randomised search (150 candidates, 5-fold
# stratified CV on the training set, scored by ROC AUC). Copied here so the figure
# can be regenerated without re-running the search. Update if the search changes.
TUNED_LGBM_PARAMS = {
    "colsample_bytree": 0.7881441800834066,
    "learning_rate": 0.00406911171503886,
    "max_depth": 5,
    "min_child_samples": 78,
    "n_estimators": 1585,
    "num_leaves": 47,
    "reg_alpha": 2.3001625484016044,
    "reg_lambda": 4.392834009327353,
    "subsample": 0.5614053909228669,
    "subsample_freq": 5,
}

# Categorical slots 1 and 2 of the reference data-viz palette.
CHAMPION_COLOUR = "#2a78d6"
CHALLENGER_COLOUR = "#eb6834"
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def champion() -> Pipeline:
    """Logistic regression, as in notebook 03."""
    return Pipeline(
        [
            (
                "prep",
                ColumnTransformer(
                    [
                        ("num", StandardScaler(), NUM_VARS),
                        (
                            "cat",
                            OneHotEncoder(drop="first", handle_unknown="ignore"),
                            CAT_VARS,
                        ),
                    ]
                ),
            ),
            ("clf", RegularisedLogitClassifier(maxiter=1000, alpha=0.0)),
        ]
    )


def challenger() -> LightGBMBinaryClassifier:
    """LightGBM with the hyperparameters selected by CV in notebook 04."""
    return LightGBMBinaryClassifier(
        **TUNED_LGBM_PARAMS,
        random_state=RANDOM_SEED,
        lgbm_params={"verbose": -1, "n_jobs": 1},
    )


def gini(y, score) -> float:
    return 2 * roc_auc_score(y, score) - 1


def main() -> None:
    split_dir = DATA / "processed" / "basic_data_prep"
    d = {f.stem: pd.read_csv(f) for f in split_dir.glob("*.csv")}
    y_train = d["y_train"].to_numpy().ravel()
    y_test = d["y_test"].to_numpy().ravel()

    # Same folds as the search in notebook 04
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    models = {
        "Champion: logistic regression": (champion(), CHAMPION_COLOUR),
        "Challenger: tuned LightGBM": (challenger(), CHALLENGER_COLOUR),
    }

    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=200)
    ax.plot([0, 1], [0, 1], color=INK_MUTED, lw=1, ls="--", label="Random (Gini 0)")

    print(
        f"{'Model':32} {'CV Gini':>15} {'Train Gini':>10} {'Test Gini':>10} "
        f"{'Test AUC':>9}"
    )
    for name, (model, colour) in models.items():
        cv_auc = cross_val_score(
            model, d["X_train"], y_train, cv=cv, scoring="roc_auc", n_jobs=-1
        )
        cv_gini = f"{2 * cv_auc.mean() - 1:.3f} ± {2 * cv_auc.std():.3f}"
        results = ModelRunner(model, d["X_train"], y_train, d["X_test"], y_test).run()
        pred_train, pred_test = results["pred_train"], results["pred_test"]
        g_train, g_test = gini(y_train, pred_train), gini(y_test, pred_test)
        print(
            f"{name:32} {cv_gini:>15} {g_train:10.3f} {g_test:10.3f} "
            f"{roc_auc_score(y_test, pred_test):9.3f}"
        )
        fpr, tpr, _ = roc_curve(y_test, pred_test)
        ax.plot(fpr, tpr, color=colour, lw=2, label=f"{name} (Gini {g_test:.2f})")

    ax.set(xlim=(0, 1), ylim=(0, 1.01), aspect="equal")
    ax.set_xlabel("False positive rate", color=INK_MUTED)
    ax.set_ylabel("True positive rate", color=INK_MUTED)
    ax.set_title(
        "ROC on the hold-out test set (n = 6,000)", color=INK, loc="left", pad=10
    )
    ax.grid(color=GRID, lw=0.8)
    ax.tick_params(colors=INK_MUTED, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(loc="lower right", frameon=False, labelcolor=INK, fontsize=9)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, bbox_inches="tight", facecolor="white")
    print(f"Saved {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
