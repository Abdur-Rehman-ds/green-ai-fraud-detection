"""The four models with the fixed settings from the project specification (Part C)."""
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


def get_models(seed=42, n_jobs=1, pos_weight=1.0, use_weights=True):
    """Return the four configured, unfitted models in a dictionary.

    Parameters
    ----------
    seed : random_state for every model
    n_jobs : number of cores for Random Forest and XGBoost (1 = single core, as specified).
        LogisticRegression (lbfgs, binary) and DecisionTree have no n_jobs parameter.
    pos_weight : legit/fraud ratio of the TRAINING labels (see data.compute_pos_weight);
        used only as XGBoost scale_pos_weight when use_weights is True
    use_weights : True for the class_weight scenario (class weights on), False for the
        undersample scenario (no weights, the data is already rebalanced)

    Returns
    -------
    dict with keys: LogisticRegression, DecisionTree, RandomForest, XGBoost
    """
    sk_weight = "balanced" if use_weights else None
    rf_weight = "balanced_subsample" if use_weights else None
    xgb_weight = float(pos_weight) if use_weights else 1.0

    return {
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            class_weight=sk_weight,
            random_state=seed,
        ),
        "DecisionTree": DecisionTreeClassifier(
            max_depth=10,
            min_samples_leaf=5,
            class_weight=sk_weight,
            random_state=seed,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=100,
            max_depth=12,
            min_samples_leaf=2,
            class_weight=rf_weight,
            n_jobs=n_jobs,
            random_state=seed,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            scale_pos_weight=xgb_weight,
            n_jobs=n_jobs,
            random_state=seed,
            verbosity=0,
        ),
    }
