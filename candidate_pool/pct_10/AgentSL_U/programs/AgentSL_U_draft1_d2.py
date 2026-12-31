import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import average_precision_score


class FraudAgent:
    def __init__(self):
        self.drop_cols = ["TransactionID", "TransactionDT", "isFraud"]
        self.feature_cols: list[str] = []
        self.cat_cols: list[str] = []
        self.num_cols: list[str] = []
        self.enc_maps: dict[str, dict] = {}      # cat_col -> {category: smoothed_mean}
        self.global_rate: float = 0.0
        self.medians: pd.Series | None = None
        self.model: XGBClassifier | None = None

    @staticmethod
    def _is_categorical(series: pd.Series) -> bool:
        return (
            isinstance(series.dtype, pd.CategoricalDtype)
            or pd.api.types.is_object_dtype(series)
            or pd.api.types.is_string_dtype(series)
        )

    def fit(self, labeled_df: pd.DataFrame, unlabeled_df: pd.DataFrame | None = None):
        if "isFraud" not in labeled_df.columns:
            raise ValueError("labeled_df must contain the 'isFraud' column.")

        y = labeled_df["isFraud"].to_numpy(dtype=int)

        # Feature matrix WITHOUT target/time/id
        X_df = labeled_df.drop(columns=[c for c in self.drop_cols if c in labeled_df.columns]).copy()
        self.feature_cols = list(X_df.columns)
        self.cat_cols = [c for c in self.feature_cols if self._is_categorical(X_df[c])]
        self.num_cols = [c for c in self.feature_cols if c not in self.cat_cols]

        # --- Target-mean encoding for categoricals (with Laplace smoothing) ---
        self.global_rate = y.mean()
        self.enc_maps = {}
        for c in self.cat_cols:
            counts = X_df[c].value_counts()
            # FIX: use labeled_df instead of X_df, since X_df has already dropped "isFraud"
            category_means = labeled_df.groupby(c)["isFraud"].mean()
            k = 5  # smoothing strength
            enc_map = {}
            for cat in category_means.index:
                cnt = counts.get(cat, 0)
                mean = category_means[cat]
                smoothed = (cnt * mean + k * self.global_rate) / (cnt + k)
                enc_map[cat] = smoothed
            # Unseen categories at predict time default to global_rate
            self.enc_maps[c] = enc_map

        # --- Numeric imputation ---
        if self.num_cols:
            num_df = X_df[self.num_cols].apply(pd.to_numeric, errors="coerce")
            self.medians = num_df.median().fillna(0.0)
            num_arr = num_df.fillna(self.medians).fillna(0.0).to_numpy(dtype=np.float32)
        else:
            num_arr = np.empty((len(X_df), 0), dtype=np.float32)

        # --- Categorical encoding ---
        if self.cat_cols:
            cat_arr = np.zeros((len(X_df), len(self.cat_cols)), dtype=np.float32)
            for i, c in enumerate(self.cat_cols):
                map_dict = self.enc_maps[c]
                vals = X_df[c].fillna("MISSING").astype(str).map(map_dict)
                vals = vals.fillna(self.global_rate)
                cat_arr[:, i] = vals.to_numpy(dtype=np.float32)
            X = np.hstack([num_arr, cat_arr]) if num_arr.size else cat_arr
        else:
            X = num_arr

        # --- XGBoost classifier ---
        self.model = XGBClassifier(
            n_estimators=300,
            learning_rate=0.03,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            tree_method="hist",
            random_state=42,
            verbosity=0,
        )
        self.model.fit(X, y)
        return self

    def predict(self, X_df: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Call fit() before predict().")

        # Drop ID/time/target if present
        X_raw = X_df.drop(columns=[c for c in self.drop_cols if c in X_df.columns]).copy()
        # Reindex to match training columns (adds missing as NaN)
        X_raw = X_raw.reindex(columns=self.feature_cols)

        # Numerical part
        if self.num_cols:
            num_df = X_raw[self.num_cols].apply(pd.to_numeric, errors="coerce")
            num_arr = num_df.fillna(self.medians).fillna(0.0).to_numpy(dtype=np.float32)
        else:
            num_arr = np.empty((len(X_raw), 0), dtype=np.float32)

        # Categorical part
        if self.cat_cols:
            cat_arr = np.zeros((len(X_raw), len(self.cat_cols)), dtype=np.float32)
            for i, c in enumerate(self.cat_cols):
                map_dict = self.enc_maps[c]
                vals = X_raw[c].fillna("MISSING").astype(str).map(map_dict)
                vals = vals.fillna(self.global_rate)
                cat_arr[:, i] = vals.to_numpy(dtype=np.float32)
            X = np.hstack([num_arr, cat_arr]) if num_arr.size else cat_arr
        else:
            X = num_arr

        probs = self.model.predict_proba(X)[:, 1]
        return np.clip(probs.astype(np.float64), 0.0, 1.0)


# -------------------------------------------------------------------------
# Optional self-check (run with: python fraud_agent.py)
# -------------------------------------------------------------------------
def run_self_check() -> None:
    import sys
    import numpy as np
    import pandas as pd
    from sklearn.metrics import average_precision_score

    seed0_path = Path(__file__).resolve().parent.parent / "data" / "processed" / "pct_1" / "seed_0" / "labeled_set.csv"
    if not seed0_path.exists():
        raise FileNotFoundError(f"[FAIL] Missing {seed0_path}. Run data splits first.")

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
    print(f"[PASS] Warm-start sanity check (pct_1/seed_0 5-fold PR-AUC on Labeled Set): {pr_auc:.4f}")


if __name__ == "__main__":
    run_self_check()