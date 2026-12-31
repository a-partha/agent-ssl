"""FraudAgent: LightGBM with native categorical handling and average-precision focus."""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier


class FraudAgent:
    def __init__(self):
        self.drop_cols = ["TransactionID", "TransactionDT", "isFraud"]
        self.cat_cols: list[str] = []
        self.num_cols: list[str] = []
        self.feature_cols: list[str] = []
        self.model: LGBMClassifier | None = None
        # Store trained category values per column for unseen‑category safety
        self.cat_trained_values: dict[str, set[str]] = {}

    @staticmethod
    def _is_categorical(series: pd.Series) -> bool:
        return (
            isinstance(series.dtype, pd.CategoricalDtype)
            or pd.api.types.is_object_dtype(series)
            or pd.api.types.is_string_dtype(series)
        )

    def _prepare_features(self, df: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        X = df.drop(columns=[c for c in self.drop_cols if c in df.columns]).copy()
        if fit:
            self.cat_cols = [c for c in X.columns if self._is_categorical(X[c])]
            self.num_cols = [c for c in X.columns if c not in self.cat_cols]
            self.feature_cols = list(X.columns)
            self.cat_trained_values = {c: set(X[c].unique()) for c in self.cat_cols}
        else:
            X = X.reindex(columns=self.feature_cols)
        return X

    def fit(self, labeled_df: pd.DataFrame, unlabeled_df: pd.DataFrame | None = None):
        if "isFraud" not in labeled_df.columns:
            raise ValueError("labeled_df must contain the 'isFraud' column.")
        y = labeled_df["isFraud"].to_numpy(dtype=int)
        X = self._prepare_features(labeled_df, fit=True)

        # Preprocess: fill missing, enforce types
        for c in self.cat_cols:
            X[c] = X[c].fillna("MISSING").astype('category')
        for c in self.num_cols:
            X[c] = pd.to_numeric(X[c], errors="coerce").fillna(0.0)

        self.model = LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            min_data_in_node=20,
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight="balanced",
            objective="binary",
            metric="average_precision",
            verbose=-1,
            cat_feature=self.cat_cols,
            handle_unknown='ignore',  # safely handle unseen categories
        )
        self.model.fit(X, y)
        return self

    def predict(self, X_df: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Call fit() before predict().")
        X = self._prepare_features(X_df, fit=False)

        # Preprocess cats: fill missing, enforce category dtype
        for c in self.cat_cols:
            X[c] = X[c].fillna("MISSING").astype('category')
        # Preprocess numerics
        for c in self.num_cols:
            X[c] = pd.to_numeric(X[c], errors="coerce").fillna(0.0)

        # Ensure all expected columns exist
        for c in self.feature_cols:
            if c not in X.columns:
                X[c] = 0.0

        probs = np.asarray(
            self.model.predict_proba(X[self.feature_cols])[:, 1],
            dtype=np.float64,
        ).ravel()
        return np.clip(probs, 0.0, 1.0)


# Minimal interface sanity‑check (synthetic, no disk I/O)
if __name__ == "__main__":
    import sys
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import average_precision_score

    np.random.seed(42)
    n = 5000
    X = pd.DataFrame({
        "TransactionID": range(n),
        "TransactionDT": np.arange(n),
        "feature_num": np.random.randn(n),
        "feature_cat": ["cat_a", "cat_b", "cat_c"] * (n // 3),
        "isFraud": np.random.choice(0, 1, p=[0.99, 0.01], size=n),
    })
    y = X["isFraud"].values
    X = X.drop(columns=["TransactionID", "TransactionDT", "isFraud"])

    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    oof = np.zeros(n, dtype=np.float64)
    for tr, val in skf.split(X, y):
        train, test = X.iloc[tr], X.iloc[val]
        agent = FraudAgent()
        agent.fit(train, unlabeled_df=None)
        preds = agent.predict(test)
        assert preds.ndim == 1 and len(preds) == len(test)
        assert np.isfinite(preds).all()
        assert (preds >= 0.0).all() and (preds <= 1.0).all()
        oof[val] = preds

    pr_auc = float(average_precision_score(y, oof))
    print(f"[PASS] Synthetic PR-AUC: {pr_auc:.4f}")
    print("[PASS] FraudAgent interface and plumbing verified on synthetic data.")