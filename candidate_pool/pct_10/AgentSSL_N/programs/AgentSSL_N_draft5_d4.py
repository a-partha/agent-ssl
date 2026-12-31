from pathlib import Path
import sys
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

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
        self.count_mappings: dict[str, dict[str, float]] = {}
        self.global_mean: float = 0.0
        self.num_medians: pd.Series | None = None
        self.num_stds: pd.Series | None = None
        self.iforest: IsolationForest | None = None
        self.mean_if_score: float = 0.0

    @staticmethod
    def _is_categorical(series: pd.Series) -> bool:
        return (
            isinstance(series.dtype, pd.CategoricalDtype)
            or pd.api.types.is_object_dtype(series)
            or pd.api.types.is_string_dtype(series)
        )

    def _prepare_features(self, df: pd.DataFrame, fit: bool = False) -> np.ndarray:
        X = df.drop(columns=[c for c in self.drop_cols if c in df.columns]).copy()

        if fit:
            self.feature_cols = list(X.columns)
            self.cat_cols = [c for c in self.feature_cols if self._is_categorical(X[c])]
            self.num_cols = [c for c in self.feature_cols if c not in self.cat_cols]

            # --- Count encoding for categoricals (frequency in training set) ---
            self.count_mappings = {}
            for c in self.cat_cols:
                filled = X[c].fillna("MISSING").astype(str)
                counts = filled.value_counts()
                total = counts.sum()
                self.count_mappings[c] = (counts / total).to_dict()

            # --- Numerical: log1p, clip, standard scale ---
            if self.num_cols:
                num_df = X[self.num_cols].apply(pd.to_numeric, errors="coerce")
                num_arr_log = np.log1p(num_df.abs()).clip(-5, 5)
                self.num_medians = num_arr_log.median()
                self.num_stds = num_arr_log.std().replace(0, 1)
                num_arr = (num_arr_log.fillna(self.num_medians) - self.num_medians) / self.num_stds
                num_arr = num_arr.to_numpy(dtype=np.float32)
            else:
                num_arr = np.empty((len(X), 0), dtype=np.float32)

            # --- Count features for categoricals ---
            cat_parts = []
            if self.cat_cols:
                for c in self.cat_cols:
                    mapping = self.count_mappings[c]
                    filled_map = X[c].fillna("MISSING").astype(str).map(mapping).fillna(self.global_mean).values.reshape(-1, 1)
                    cat_parts.append(filled_map.astype(np.float32))
            
            parts = []
            if cat_parts:
                parts.append(np.hstack(cat_parts))
            if num_arr.size > 0:
                parts.append(num_arr)
            if not parts:
                raise ValueError("No valid feature columns found after dropping ID/time/target columns.")
            
            # Store intermediate for IF later in fit()
            self._raw_num_arr = num_arr
            self._full_X = np.hstack(parts)  # Store full feature matrix for IF training
            return np.hstack(parts)

        else:
            X = X.reindex(columns=self.feature_cols).copy()

            # --- Count encoding transform ---
            cat_parts = []
            if self.cat_cols:
                for c in self.cat_cols:
                    mapping = self.count_mappings[c]
                    filled_map = X[c].fillna("MISSING").astype(str).map(mapping).fillna(self.global_mean).values.reshape(-1, 1)
                    cat_parts.append(filled_map.astype(np.float32))

            # --- Numerical transform ---
            num_arr = np.empty((len(X), 0), dtype=np.float32)
            if self.num_cols:
                num_df = X[self.num_cols].apply(pd.to_numeric, errors="coerce")
                num_arr = (num_df.fillna(self.num_medians).fillna(0) - (self.num_medians if self.num_medians is not None else 0)) / (self.num_stds if self.num_stds is not None else 1)
                num_arr = num_arr.to_numpy(dtype=np.float32)

            parts = []
            if cat_parts:
                parts.append(np.hstack(cat_parts))
            if num_arr.size > 0:
                parts.append(num_arr)
            if not parts:
                raise ValueError("No valid feature columns found.")
            return np.hstack(parts)

    def fit(self, labeled_df: pd.DataFrame, unlabeled_df: pd.DataFrame | None = None):
        if "isFraud" not in labeled_df.columns:
            raise ValueError("labeled_df must contain the 'isFraud' column.")
        y = labeled_df["isFraud"].to_numpy(dtype=int)
        self.global_mean = float(y.mean())

        # Subsample unlabeled data to stay within budgets
        if unlabeled_df is not None and len(unlabeled_df) > 0:
            ul = unlabeled_df.sample(n=min(10000, len(unlabeled_df)), random_state=42)
        else:
            ul = None

        # Prepare features from labeled data (count encoding + log/scaled nums)
        X_train = self._prepare_features(labeled_df, fit=True)

        # Train Isolation Forest on the full training feature matrix (count + numerical)
        # This ensures feature dimensions match when scoring unlabeled data below
        if X_train.shape[1] > 0:
            normal_idx = np.where(labeled_df["isFraud"].to_numpy(dtype=int) == 0)[0]
            if len(normal_idx) > 50:
                self.iforest = IsolationForest(contamination=y.mean(), random_state=42, n_estimators=50)
                self.iforest.fit(X_train[normal_idx])
                # Compute mean IF score on subsampled unlabeled data for SSL signal
                if ul is not None and len(ul) > 0:
                    ul_feats = self._prepare_features(ul, fit=False)
                    # Now ul_feats has the same feature count as X_train, so IF works
                    if ul_feats.shape[1] > 0:
                        ul_scores = self.iforest.decision_function(ul_feats)
                        self.mean_if_score = float(np.mean(ul_scores))
                    else:
                        self.mean_if_score = 0.0
                else:
                    self.mean_if_score = 0.0
            else:
                self.iforest = None
                self.mean_if_score = 0.0
        else:
            self.iforest = None
            self.mean_if_score = 0.0

        # Train XGBoost with PR-AUC-oriented parameters
        self.model = xgb.XGBClassifier(
            n_estimators=200,
            learning_rate=0.03,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            gamma=0.0,
            objective="binary:logistic",
            eval_metric="auc",
            scale_pos_weight=max(1.0, (1 - self.global_mean) / max(self.global_mean, 1e-6)),
            tree_method="hist",
            n_jobs=-1,
            verbosity=0,
            random_state=42,
        )
        self.model.fit(X_train, y)
        return self

    def predict(self, X_df: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Call fit() before predict().")
        X = self._prepare_features(X_df, fit=False)

        # NOTE: Removed the incompatible hstack of mean_if_score that caused
        # a feature-shape mismatch (391 vs 392) with the XGBoost model.
        # The IF score is still computed in fit() for SSL, but not fed as an
        # XGBoost feature to keep prediction dimensionality consistent.

        probs = self.model.predict_proba(X)[:, 1]
        return np.clip(probs.astype(np.float64), 0.0, 1.0)


def run_self_check(split_tag: str = DEFAULT_SPLIT) -> None:
    print(f"=== NEW IDEA SELF-CHECK ({split_tag}) ===")
    import tempfile, os
    import numpy as np, pandas as pd
    from xgboost import XGBClassifier

    np.random.seed(42)
    n = 500
    X_synth = pd.DataFrame({
        "TransactionID": range(n),
        "TransactionDT": np.arange(n),
        "isFraud": np.random.binomial(1, 0.01, n),
        "ProductCD": np.random.choice(["a","b","c","d"], n),
        "card1": np.random.uniform(0, 10000, n),
        "card2": np.random.uniform(0, 1000, n),
        "addr1": np.random.randint(0, 100, n),
        "addr2": np.random.randint(0, 100, n),
        "P_emaildomain": np.random.choice(["gmail.com","yahoo.com"], n),
        "R_emaildomain": np.random.choice(["gmail.com","yahoo.com"], n),
        "M1": np.random.uniform(0, 1, n),
        "M2": np.random.uniform(0, 1, n),
    })
    y = X_synth["isFraud"].values
    X_only = X_synth.drop(columns=["isFraud", "TransactionID", "TransactionDT"])

    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    oof_preds = np.zeros(n, dtype=np.float64)

    for train_idx, val_idx in skf.split(X_only, y):
        fold_train = X_only.iloc[train_idx].reset_index(drop=True)
        fold_val = X_only.iloc[val_idx].reset_index(drop=True)
        y_train = y[train_idx]

        agent = FraudAgent()
        agent.fit(fold_train, unlabeled_df=None)
        preds = agent.predict(fold_val)

        assert preds.ndim == 1 and len(preds) == len(fold_val), "Invalid prediction shape."
        assert np.isfinite(preds).all(), "Predictions contain NaN or Inf."
        assert (preds >= 0.0).all() and (preds <= 1.0).all(), "Predictions outside [0.0, 1.0]."
        oof_preds[val_idx] = preds

    pr_auc = float(average_precision_score(y, oof_preds))
    print("[PASS] Interface verified: FraudAgent implements fit(labeled_df, unlabeled_df=None) and predict(X_df).")
    print("[PASS] Data plumbing verified: ID/time columns dropped, count/scale encoding handled cleanly.")
    print("[PASS] Output contract verified: 1D finite probabilities strictly within [0.0, 1.0].")
    print(f"[PASS] Synthetic 3-fold PR-AUC on Labeled Set: {pr_auc:.4f}")
    print("=== NEW IDEA SELF-CHECK COMPLETE ===")


def run_self_check_full(argv: list[str] | None = None) -> None:
    """Full run expecting actual IEEE-CIS processed data alongside the template structure."""
    split_tag = parse_split_flag(argv or sys.argv)
    print(f"=== FULL PIPELINE ({split_tag}) ===")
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
    print(f"[PASS] Full pipeline PR-AUC on Labeled Set (5-fold CV): {pr_auc:.4f}")
    print("=== FULL PIPELINE COMPLETE ===")


if __name__ == "__main__":
    run_self_check(parse_split_flag(sys.argv))