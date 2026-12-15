"""Data loading, splitting, scaling and imbalance handling for the Green AI fraud detection project."""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

REQUIRED_COLUMNS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"]
SCALE_COLUMNS = ["Time", "Amount"]


def load_data(path, drop_duplicates=True):
    """Load creditcard.csv, verify columns, remove duplicates.

    Returns
    -------
    df : pandas.DataFrame
        Cleaned data with columns in the order Time, V1..V28, Amount, Class.
    stats : dict
        Dataset statistics before and after duplicate removal.
    """
    df = pd.read_csv(path)

    # FR-1: verify columns
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    df = df[REQUIRED_COLUMNS]

    bad_labels = set(df["Class"].unique()) - {0, 1}
    if bad_labels:
        raise ValueError(f"Class column has unexpected values: {sorted(bad_labels)}")

    # FR-2: statistics before cleaning
    n_raw = len(df)
    fraud_raw = int((df["Class"] == 1).sum())
    na_per_col = df.isna().sum()
    stats = {
        "rows_raw": n_raw,
        "columns": df.shape[1],
        "missing_values_total": int(na_per_col.sum()),
        "missing_by_column": {k: int(v) for k, v in na_per_col.items() if v > 0},
        "dtype_counts": {str(k): int(v) for k, v in df.dtypes.value_counts().items()},
        "legit_raw": n_raw - fraud_raw,
        "fraud_raw": fraud_raw,
        "fraud_rate_raw_pct": round(100 * fraud_raw / n_raw, 4),
    }

    # FR-3: duplicates
    n_dup = int(df.duplicated().sum())
    stats["duplicates_found"] = n_dup
    if drop_duplicates:
        df = df.drop_duplicates().reset_index(drop=True)
    stats["duplicates_removed"] = n_dup if drop_duplicates else 0

    # Statistics after cleaning
    n_clean = len(df)
    fraud_clean = int((df["Class"] == 1).sum())
    stats.update({
        "rows_clean": n_clean,
        "legit_clean": n_clean - fraud_clean,
        "fraud_clean": fraud_clean,
        "fraud_rate_clean_pct": round(100 * fraud_clean / n_clean, 4),
    })
    return df, stats


def make_split(df, seed=42, test_size=0.2):
    """Stratified train/test split, then scale Time and Amount (train-fitted only).

    The split happens BEFORE any fitting. The scaler is fitted on the training
    rows only and then applied to both train and test (FR-4, FR-5, NFR-4).

    Returns
    -------
    X_train, X_test : pandas.DataFrame
    y_train, y_test : pandas.Series
    scaler : fitted sklearn RobustScaler (for Time and Amount)
    """
    X = df.drop(columns=["Class"])
    y = df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    scaler = RobustScaler()
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train[SCALE_COLUMNS] = scaler.fit_transform(X_train[SCALE_COLUMNS])  # fit on train only
    X_test[SCALE_COLUMNS] = scaler.transform(X_test[SCALE_COLUMNS])        # transform only

    return X_train, X_test, y_train, y_test, scaler


def undersample(X, y, ratio=10, seed=42):
    """Training-only undersampling: all fraud rows + `ratio` legit rows per fraud row.

    Call this ONLY with training data. The test set is never resampled (FR-7, FR-8).
    Returns shuffled (X_res, y_res); the original index labels are kept so the
    selected rows can be traced back to the training set.
    """
    fraud_idx = y.index[y == 1]
    legit_idx = y.index[y == 0]

    n_legit_keep = ratio * len(fraud_idx)
    if len(fraud_idx) == 0:
        raise ValueError("No fraud rows found in y; cannot undersample.")
    if n_legit_keep > len(legit_idx):
        raise ValueError(
            f"Not enough legitimate rows: need {n_legit_keep}, have {len(legit_idx)}."
        )

    legit_keep = legit_idx.to_series().sample(n=n_legit_keep, random_state=seed).index
    keep = fraud_idx.append(legit_keep)
    keep = keep.to_series().sample(frac=1.0, random_state=seed).index  # shuffle

    return X.loc[keep], y.loc[keep]


def compute_pos_weight(y):
    """Legit/fraud count ratio of the given (training) labels, used as XGBoost scale_pos_weight."""
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0:
        raise ValueError("No fraud rows found in y; cannot compute pos_weight.")
    return n_neg / n_pos
