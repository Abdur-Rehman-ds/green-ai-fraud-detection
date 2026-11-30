"""Data loading and checks for the Green AI fraud detection project."""
import pandas as pd

REQUIRED_COLUMNS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"]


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
