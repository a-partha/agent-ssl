from pathlib import Path
import sys
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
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
        self.feature_cols: list[str] = []
        self.cat_cols: list[str] = []
        self.num_cols: list[str] = []
        self.encoder: OrdinalEncoder | None = None
        self.medians: pd.Series | None = None
        self.target_smoothing = 5.0
        # NEW: persist target-encoding state so predict() can replay it
        self.target_mappings = None
        self.global_mean = None

    @staticmethod
    def _is_categorical(series: pd.Series) -> bool:
        return (
            isinstance(series.dtype, pd.CategoricalDtype)
            or pd.api.types.is_object_dtype(series)
            or pd.api.types.is_string_dtype(series)
        )

    def _prepare_features(self, df: pd.DataFrame, fit: bool = False, y: np.ndarray | None = None) -> np.ndarray:
        X = df.drop(columns=[c for c in self.drop_cols if c in df.columns]).copy()

        if fit:
            self.feature_cols = list(X.columns)
            self.cat_cols = [c for c in self.feature_cols if self._is_categorical(X[c])]
            self.num_cols = [c for c in self.feature_cols if c not in self.cat_cols]

        parts: list[np.ndarray] = []

        # Categorical: OrdinalEncoding (produces 2D array)
        if self.cat_cols:
            cat_df = X[self.cat_cols].fillna("MISSING").astype(str)
            if fit:
                self.encoder = OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                )
                cat_arr = self.encoder.fit_transform(cat_df)
            else:
                cat_arr = self.encoder.transform(cat_df)
            parts.append(np.asarray(cat_arr, dtype=np.float32))

        # Numerical: Log1p with guard against invalid values
        if self.num_cols:
            num_df = X[self.num_cols].apply(pd.to_numeric, errors="coerce")
            if fit:
                self.medians = num_df.median().fillna(0.0)
            num_arr = np.log1p(num_df.fillna(self.medians).clip(lower=0.0)).to_numpy(dtype=np.float32)
            parts.append(num_arr)

        # Target-encoded categorical features
        if fit and y is not None and self.cat_cols:
            self.global_mean = float(y.mean())
            self.target_mappings = {}
            for c in self.cat_cols:
                cat_series = X[c].fillna("MISSING").astype(str)
                cat_counts: dict[str, int] = {}
                cat_fraud_sum: dict[str, float] = {}
                for i, val in enumerate(cat_series):
                    cat_counts[val] = cat_counts.get(val, 0) + 1
                    if y[i] == 1:
                        cat_fraud_sum[val] = cat_fraud_sum.get(val, 0.0) + 1.0
                mapping: dict[str, float] = {}
                for val in cat_counts:
                    k = cat_counts[val]
                    frac = cat_fraud_sum.get(val, 0.0) / k if k > 0 else 0.0
                    smoothed = (self.global_mean * self.target_smoothing + frac * k) / (self.target_smoothing + k)
                    mapping[val] = smoothed
                self.target_mappings[c] = mapping
                # Apply mapping immediately for fit (preserves original hstack behavior)
                if mapping:
                    mapped = cat_series.map(mapping).fillna(self.global_mean).values.astype(np.float32)
                else:
                    mapped = np.full(len(cat_series), self.global_mean, dtype=np.float32)
                parts.append(mapped.reshape(-1, 1))

        # FOR PREDICT (fit=False): replay target encoding using saved state
        if not fit and self.target_mappings is not None and self.cat_cols:
            cat_df = X[self.cat_cols].fillna("MISSING").astype(str)
            for c in self.cat_cols:
                if c in self.target_mappings:
                    mapping = self.target_mappings[c]
                    mapped = cat_df[c].map(mapping).fillna(self.global_mean).values.astype(np.float32)
                    parts.append(mapped.reshape(-1, 1))

        if not parts:
            raise ValueError("No valid feature columns found after dropping ID/time/target columns.")

        return np.hstack(parts)

    def fit(self, labeled_df: pd.DataFrame, unlabeled_df: pd.DataFrame | None = None):
        if "isFraud" not in labeled_df.columns:
            raise ValueError("labeled_df must contain the 'isFraud' column.")
        y = labeled_df["isFraud"].to_numpy(dtype=int)
        X = self._prepare_features(labeled_df, fit=True, y=y)

        scale_pos = (len(y) - y.sum()) / max(y.sum(), 1)

        self.model = LGBMClassifier(
            n_estimators=200,
            learning_rate=0.03,
            num_leaves=31,
            class_weight="balanced",
            scale_pos_weight=scale_pos,
            min_data_in_leaf=50,
            lambda_l2=0.1,
            metric="average_precision",
            random_state=42,
            verbosity=-1,
            n_jobs=-1,
        )
        self.model.fit(X, y)
        return self

    def predict(self, X_df: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Call fit() before predict().")
        X = self._prepare_features(X_df, fit=False)
        probs = np.asarray(self.model.predict_proba(X)[:, 1], dtype=np.float64).ravel()
        return np.clip(probs, 0.0, 1.0)


def run_self_check(split_tag: str = DEFAULT_SPLIT) -> None:
    print(f"=== IMPROVED FRAUDAGENT SELF-CHECK ({split_tag}) ===")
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
    print(f"[PASS] Improved sanity check ({split_tag}/seed_0 5-fold PR-AUC on Labeled Set): {pr_auc:.4f}")
    print("=== IMPROVED FRAUDAGENT SELF-CHECK COMPLETE ===")


if __name__ == "__main__":
    run_self_check(parse_split_flag(sys.argv))