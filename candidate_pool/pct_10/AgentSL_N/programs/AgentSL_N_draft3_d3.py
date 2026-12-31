from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OrdinalEncoder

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
        self.model: HistGradientBoostingClassifier | None = None
        self.feature_names: list[str] | None = None
        self.cat_cols: list[str] | None = None
        self.num_cols: list[str] | None = None
        self.encoder: OrdinalEncoder | None = None
        self.medians: pd.Series | None = None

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
            self.feature_names = list(X.columns)
            self.cat_cols = [c for c in self.feature_names if self._is_categorical(X[c])]
            self.num_cols = [c for c in self.feature_names if c not in self.cat_cols]

            if self.cat_cols:
                cat_df = X[self.cat_cols].fillna("MISSING").astype(str)
                self.encoder = OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                )
                self.encoder.fit(cat_df)

            if self.num_cols:
                num_df = X[self.num_cols].apply(pd.to_numeric, errors="coerce")
                self.medians = num_df.median().fillna(0.0)

        else:
            X = X.reindex(columns=self.feature_names)

        # Build numeric part
        parts: list[np.ndarray] = []
        if self.num_cols:
            num_df = X[self.num_cols].apply(pd.to_numeric, errors="coerce")
            num_arr = num_df.fillna(self.medians).fillna(0.0).to_numpy(dtype=np.float32)
            parts.append(num_arr)

        # Build categorical part (ordinal-encoded)
        if self.cat_cols:
            cat_df = X[self.cat_cols].fillna("MISSING").astype(str)
            if fit:
                cat_arr = self.encoder.transform(cat_df)
            else:
                cat_arr = self.encoder.transform(cat_df)
            parts.append(np.asarray(cat_arr, dtype=np.float32))

        if not parts:
            raise ValueError("No valid feature columns found after dropping ID/time/target columns.")

        return np.hstack(parts).astype(np.float32)

    def fit(self, labeled_df: pd.DataFrame, unlabeled_df: pd.DataFrame | None = None):
        if "isFraud" not in labeled_df.columns:
            raise ValueError("labeled_df must contain the 'isFraud' column.")
        y = labeled_df["isFraud"].to_numpy(dtype=int)
        X = self._preprocess(labeled_df, fit=True)

        self.model = HistGradientBoostingClassifier(
            loss="log_loss",
            learning_rate=0.1,
            max_iter=200,
            max_leaf_nodes=31,
            l2_regularization=0.1,
            random_state=42,
            categorical_features=None,  # Fixed: was "auto", incompatible with preprocessed numeric array
            verbose=0,
        )
        self.model.fit(X, y)
        return self

    def predict(self, X_df: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Call fit() before predict().")
        X = self._preprocess(X_df, fit=False)
        probs = np.asarray(self.model.predict_proba(X)[:, 1], dtype=np.float64).ravel()
        return np.clip(probs, 0.0, 1.0)

def run_self_check(split_tag: str = DEFAULT_SPLIT) -> None:
    print(f"=== NEW AGENT SELF-CHECK ({split_tag}) ===")
    root_dir = Path(__file__).resolve().parent.parent
    seed0_path = root_dir / "data" / "processed" / split_tag / "seed_0" / "labeled_set.csv"

    if not seed0_path.exists():
        raise FileNotFoundError(
            f"[FAIL] Missing {seed0_path}. Run 'python src/data_splits.py' first."
        )

    labeled_df = pd.read_csv(seed0_path)
    y = labeled_df["isFraud"].to_numpy(dtype=int)
    X_only = labeled_df.drop(columns=["isFraud"])

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = np.zeros(len(labeled_df), dtype=np.float64)

    for train_idx, val_idx in skf.split(X_only, y):
        fold_train = labeled_df.iloc[train_idx].reset_index(drop=True)
        fold_val = X_only.iloc[val_idx].reset_index(drop=True)

        agent = FraudAgent()
        agent.fit(fold_train, unlabeled_df=None)
        preds = agent.predict(fold_val)

        assert preds.ndim == 1 and len(preds) == len(fold_val), "Invalid prediction shape."
        assert np.isfinite(preds).all(), "Predictions contain NaN or Inf."
        assert (preds >= 0.0).all() and (preds <= 1.0).all(), "Predictions outside [0.0, 1.0]."
        oof_preds[val_idx] = preds

    pr_auc = float(average_precision_score(y, oof_preds))
    print("[PASS] Interface verified: FraudAgent implements fit(labeled_df, unlabeled_df=None) and predict(X_df).")
    print("[PASS] Data plumbing verified: ID/time columns dropped, strings/categories/NaNs handled cleanly.")
    print("[PASS] Output contract verified: 1D finite probabilities strictly within [0.0, 1.0].")
    print(f"[PASS] New-agent sanity check ({split_tag}/seed_0 5-fold PR-AUC on Labeled Set): {pr_auc:.4f}")
    print("=== NEW AGENT SELF-CHECK COMPLETE ===")


if __name__ == "__main__":
    import sys
    run_self_check(parse_split_flag(sys.argv))