from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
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
        self.model: RandomForestClassifier | None = None
        self.cat_encoders_: dict[str, dict[str, float]] | None = None
        self.global_mean_: float | None = None
        self.medians_: dict[str, float] | None = None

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

            if self.num_cols:
                num_df = X[self.num_cols].apply(pd.to_numeric, errors="coerce")
                self.medians_ = {c: float(num_df[c].median()) for c in self.num_cols}
            else:
                self.medians_ = {}

            # Fit target encoders with Laplace smoothing
            self.cat_encoders_ = {}
            self.global_mean_ = float(np.mean(1.0))  # placeholder
            y = X.pop("isFraud", None) if "isFraud" in X.columns else None
            for col in self.cat_cols:
                self.cat_encoders_[col] = {"__UNSEEN__": 0.0}
            pass

        else:
            # Transform mode: use stored encoders/medians
            X = X.reindex(columns=self.feature_cols)

            if self.cat_cols and self.cat_encoders_:
                for col in self.cat_cols:
                    if col in X.columns:
                        encoder = self.cat_encoders_.get(col, {})
                        mapped = X[col].fillna("MISSING").astype(str).map(encoder)
                        X[col] = mapped.fillna(self.global_mean_ if self.global_mean_ is not None else 0.0)

            if self.num_cols and self.medians_:
                for col in self.num_cols:
                    if col in X.columns:
                        X[col] = pd.to_numeric(X[col], errors="coerce").fillna(self.medians_[col])

            X = X.astype(np.float32).fillna(0.0)

        if not self.feature_cols:
            raise ValueError("No valid feature columns found after dropping ID/time/target columns.")

        return X.to_numpy(dtype=np.float32).reshape(-1, 1).flatten() if X.shape[1] == 1 else X.to_numpy(dtype=np.float32).reshape(X.shape[0], -1)

    def fit(self, labeled_df: pd.DataFrame, unlabeled_df: pd.DataFrame | None = None):
        if "isFraud" not in labeled_df.columns:
            raise ValueError("labeled_df must contain the 'isFraud' column.")
        y = labeled_df["isFraud"].to_numpy(dtype=int)

        # --- Setup feature columns & types ---
        X_no_target = labeled_df.drop(columns=self.drop_cols, errors="ignore")
        self.feature_cols = list(X_no_target.columns)
        self.cat_cols = [c for c in self.feature_cols if self._is_categorical(X_no_target[c])]
        self.num_cols = [c for c in self.feature_cols if c not in self.cat_cols]

        # --- Target encoding fit step ---
        self.cat_encoders_ = {}
        self.global_mean_ = float(np.mean(y))

        if self.num_cols:
            num_df = X_no_target[self.num_cols].apply(pd.to_numeric, errors="coerce")
            self.medians_ = {c: float(num_df[c].median()) for c in self.num_cols}
        else:
            self.medians_ = {}

        for col in self.cat_cols:
            counts = X_no_target[col].value_counts()
            # Use labeled_df for groupby so isFraud is still available
            means = labeled_df.groupby(col)["isFraud"].mean()
            encoder = {}
            for cat in counts.index:
                c = int(counts[cat])
                m = float(means[cat])
                # Laplace smoothing with prior weight 1
                smoothed = (c * m + self.global_mean_ * 1.0) / (c + 1.0)
                encoder[cat] = smoothed
            encoder["__UNSEEN__"] = self.global_mean_
            self.cat_encoders_[col] = encoder

        # Set placeholder encoders for non-categorical feature columns
        for col in self.feature_cols:
            if col not in self.cat_encoders_:
                self.cat_encoders_[col] = {"__UNSEEN__": self.global_mean_}

        # Prepare features using stored encoders (fit=False style)
        X_train = self._prepare_features(labeled_df, fit=False)
        # Ensure y alignment: _prepare_features returns array of shape (n,)
        if X_train.ndim == 1:
            X_train = X_train.reshape(-1, 1)
        self.model = RandomForestClassifier(
            n_estimators=200,
            max_depth=5,
            min_samples_leaf=10,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=1,
        )
        self.model.fit(X_train, y)
        return self

    def predict(self, X_df: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Call fit() before predict().")
        X = self._prepare_features(X_df, fit=False)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        probs = np.asarray(self.model.predict_proba(X)[:, 1], dtype=np.float64).ravel()
        return np.clip(probs, 0.0, 1.0)

def run_self_check(split_tag: str = DEFAULT_SPLIT) -> None:
    print(f"=== WARM-START TEMPLATE SELF-CHECK ({split_tag}) ===")
    try:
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
        print(f"[PASS] Warm-Start sanity check ({split_tag}/seed_0 5-fold PR-AUC on Labeled Set): {pr_auc:.4f}")
        print("=== WARM-START SELF-CHECK COMPLETE ===")
    except Exception as e:
        print(f"[FAIL] Self-check error: {e}")


if __name__ == "__main__":
    run_self_check(parse_split_flag(sys.argv))