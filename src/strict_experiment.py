"""The strict lap-start experiment first published in commit 67c9899."""

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


NAME = "strict lap-start features + balanced weights"
THRESHOLD = 0.5
CATEGORICAL = ["circuit", "compound"]
NUMERIC = [
    "lap_number", "tyre_age", "stint_number", "laps_in_stint",
    "n_dry_compounds_used", "needs_second_compound", "is_pit_out_lap",
    "position", "is_leader", "gap_to_leader", "gap_ahead", "lapped",
    "sc_at_lap_start", "vsc_at_lap_start", "prev_lap_time", "prev_lap_delta",
    "track_temperature", "air_temperature", "rainfall",
]
FEATURES = CATEGORICAL + NUMERIC


def lightgbm_input(features):
    return features.astype({column: "category" for column in CATEGORICAL})


def classifiers():
    logistic_features = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return {
        "Logistic Regression": make_pipeline(
            logistic_features,
            LogisticRegression(class_weight="balanced", max_iter=1000),
        ),
        "LightGBM": Pipeline([
            ("features", FunctionTransformer(lightgbm_input)),
            ("classifier", LGBMClassifier(
                n_estimators=300,
                learning_rate=0.05,
                class_weight="balanced",
                random_state=42,
                deterministic=True,
                force_col_wise=True,
                n_jobs=4,
                verbosity=-1,
            )),
        ]),
    }


def predict(train, test, target, folds):
    """Yield each model's out-of-fold scores and its predictions on the 2026 holdout."""
    x_train, y_train = train[FEATURES], train[target]
    x_test = test[FEATURES]
    for name, estimator in classifiers().items():
        print(f"Training {NAME} / {name}", flush=True)
        oof = np.empty(len(train))
        for fit_rows, validation_rows in folds:
            model = clone(estimator).fit(x_train.iloc[fit_rows], y_train.iloc[fit_rows])
            oof[validation_rows] = model.predict_proba(x_train.iloc[validation_rows])[:, 1]
        estimator.fit(x_train, y_train)
        yield name, oof, estimator.predict_proba(x_test)[:, 1]
