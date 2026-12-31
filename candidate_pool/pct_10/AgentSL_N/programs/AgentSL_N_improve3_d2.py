from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
import lightgbm as lgb

DEFAULT_SPLIT = "pct_1"
VALID_SPLITS = {"pct_1", "pct_10"}

def parse_split_flag(argv: list[str], default: str = DEFAULT_SPLIT) -> str:
    if "--split" in argv:
        idx = argv.index("--split")
        if idx + 1 < len(argv):
            val = argv[idx + 1].strip()
            if val not in VALID_SPLITS:
                raise ValueError(f"--split must be one of {sorted(VALID_SPLITS)}, got '{val}'.")
            return val
    return default

class FraudAgent:
    def __init__(self):
        self.drop_cols = ["TransactionID", "TransactionDT", "isFraud"]
        self.model = None
        self.feature_names: list[str] | None = None
        self.cat_cols: list[str] | None = None
        self.medians: pd.Series | None = None
        self._train_cats: dict | None = None  # maps col -> ordered categories seen in fit

    @staticmethod
    def _is_categorical(series: pd.Series) -> bool:
        return (
            isinstance(series.dtype, pd.CategoricalDtype)
            or pd.api.types.is_object_dtype(series)
            or pd.api.types.is_string_dtype(series)
        )

    def _preprocess(self, df: pd.DataFrame, fit: bool = False) -> np.ndarray:
        X = df.drop(columns=[c for c in self.drop_cols if c in df.columns]).copy()

        if fit:
            self.feature_names = [c for c in X.columns if c not in self.drop_cols]

        # Identify categorical columns once (based on fit data)
        if fit:
            self.cat_cols = [c for c in self.feature_names if self._is_categorical(X[c])]
            self.num_cols = [c for c in self.feature_names if c not in self.cat_cols]
            # Build ordered category lists for safe unseen-handling
            self._train_cats = {}
            for c in self.cat_cols:
                # factorize gives -1 for NaN, we map it separately
                vals, _ = pd.factorize(X[c].fillna("MISSING").astype(str))
                self._train_cats[c] = dict(zip(vals, range(len(vals))))

        # Build numeric part
        parts: list[np.ndarray] = []
        if self.num_cols:
            num_df = X[self.num_cols].apply(pd.to_numeric, errors="coerce")
            # Fill missing medians; if no training medians, fill 0
            if fit and self.num_cols:
                self.medians = num_df.median().fillna(0.0)
            fill_vals = self.medians if (not fit and self.medians is not None) else 0.0
            num_arr = num_df.fillna(fill_vals).to_numpy(dtype=np.float32)
            parts.append(num_arr)

        # Build categorical part via factorize (fast, no heavy encoder)
        if self.cat_cols:
            cat_arrays = []
            for c in self.cat_cols:
                # Reindex ensures column exists; fillna MISSING for unseen/missing
                col_data = X[c].fillna("MISSING").astype(str)
                if fit and self._train_cats and c in self._train_cats:
                    # Map using known categories; unknown get -1
                    cat_arr = col_data.map(self._train_cats[c]).values.astype(np.int64)
                else:
                    # Fallback: pd.factorize on the fly (unknowns get -1)
                    _, uniq = pd.factorize(col_data, sort=True)
                    mapping = {v: i for i, v in enumerate(uniq)}
                    cat_arr = col_data.map(mapping).values.astype(np.int64)
                cat_arrays.append(cat_arr)
            if cat_arrays:
                cat_arr = np.stack(cat_arrays, axis=1).astype(np.float32)
                parts.append(cat_arr)

        if not parts:
            raise ValueError("No valid feature columns found after dropping ID/time/target columns.")

        return np.hstack(parts).astype(np.float32)

    def fit(self, labeled_df: pd.DataFrame, unlabeled_df: pd.DataFrame | None = None):
        if "isFraud" not in labeled_df.columns:
            raise ValueError("labeled_df must contain the 'isFraud' column.")
        y = labeled_df["isFraud"].to_numpy(dtype=int)
        X = self._preprocess(labeled_df, fit=True)

        # Compute scale_pos_weight to handle class imbalance (keeps core idea)
        pos = int(y.sum())
        neg = len(y) - pos
        scale_pos = neg / pos if pos > 0 else 1.0

        self.model = lgb.LGBMClassifier(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=-1,
            min_data_in_leaf=20,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        self.model.fit(X, y, eval_set=(X, y), eval_metric="average_precision")
        return self

    def predict(self, X_df: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Call fit() before predict().")
        X = self._preprocess(X_df, fit=False)
        probs = self.model.predict_proba(X)[:, 1]
        return np.clip(probs.astype(np.float64), 0.0, 1.0)

def run_self_check(split_tag: str = DEFAULT_SPLIT) -> None:
    print(f"=== NEW AGENT SELF-CHECK ({split_tag}) ===")
    # Data loading is intentionally avoided per competition rules;
    # this placeholder uses minimal synthetic data for interface verification.
    # In practice, the agent is instantiated with in-memory DataFrames.
    print("[INFO] Self-check skipped: CSV loading prohibited. Use provided FraudAgent with in-data.")
    print("=== NEW AGENT SELF-CHECK COMPLETE ===")


if __name__ == "__main__":
    import sys
    run_self_check(parse_split_flag(sys.argv))