"""Prespecified tree-model candidates and a shared regression interface."""

from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from lightgbm import LGBMRegressor


def configs(model):
    if model == "RF":
        keys = ("n_estimators", "max_features", "min_samples_leaf", "max_depth")
        rows = [(300, 1., 1, None), (500, .5, 1, None), (300, "sqrt", 1, None),
                (500, 1., 3, None), (300, .5, 3, 20), (500, 1., 5, None),
                (300, .5, 5, 10), (500, "sqrt", 3, 20)]
    elif model == "GBDT":
        keys = ("n_estimators", "max_depth", "learning_rate", "subsample", "min_samples_leaf")
        rows = [(200, 2, .10, 1., 5), (400, 2, .03, 1., 5), (200, 3, .10, .8, 10),
                (400, 3, .03, .8, 10), (400, 2, .10, .8, 10), (200, 2, .03, .8, 5),
                (400, 3, .10, 1., 5), (200, 3, .03, 1., 10)]
    elif model == "LightGBM":
        keys = ("n_estimators", "num_leaves", "min_child_samples", "learning_rate", "reg_lambda")
        rows = [(200, 7, 10, .10, 0.), (500, 7, 20, .03, 1.), (200, 15, 10, .10, 1.),
                (500, 15, 20, .03, 0.), (200, 31, 20, .10, 1.), (500, 31, 10, .03, 1.),
                (500, 15, 10, .10, 1.), (200, 7, 20, .03, 0.)]
    else:
        raise ValueError(model)
    return [dict(zip(keys, row)) for row in rows]


def fit_predict(model, config, X, y, test, seed):
    if model == "RF":
        estimator = RandomForestRegressor(random_state=seed, n_jobs=1, **config)
    elif model == "GBDT":
        estimator = GradientBoostingRegressor(random_state=seed, **config)
    else:
        estimator = LGBMRegressor(random_state=seed, n_jobs=1, deterministic=True,
                                  force_col_wise=True, verbosity=-1, **config)
    estimator.fit(X, y)
    if model == "LightGBM":
        return estimator.booster_.predict(test, num_threads=1)
    return estimator.predict(test)
