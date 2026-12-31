from typing import List, Optional
import numpy as np
import pandas as pd
from xgboost import XGBClassifier


class FraudAgent:
    def __init__(self):
        self.drop_cols = ["TransactionID", "TransactionDT", "isFraud"]
        self.feature_cols: List[str] = []
        self.cat_cols: List[str] = []
        self.num_cols: List[str] = []
        self.cat_encodings: Optional[dict] = None
        self.global_freq_median: float = 0.0
        self.medians: Optional[pd.Series] = None
        self.model: Optional[XGBClassifier] = None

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

            # Frequency encoding for categoricals
            self.cat_encodings = {}
            self.global_freq_median = 0.0
            for c in self.cat_cols:
                filled = X[c].fillna("MISSING").astype(str)
                vc = filled.value_counts()
                self.cat_encodings[c] = vc.to_dict()
                freqs = np.array(list(vc.values), dtype=np.float64)
                self.global_freq_median = np.median(freqs) if len(freqs) > 0 else 0.0

            # Median imputation stats for numerics
            if self.num_cols:
                num_df = X[self.num_cols].apply(pd.to_numeric, errors="coerce")
                self.medians = num_df.median().fillna(0.0)

        else:
            X = X.reindex(columns=self.feature_cols)

        parts: list[np.ndarray] = []

        if self.cat_cols:
            cat_df = X[self.cat_cols].fillna("MISSING").astype(str)
            cat_encoded_parts = []
            for c in self.cat_cols:
                mapping = self.cat_encodings[c]
                encoded = cat_df[c].map(mapping).fillna(self.global_freq_median).values.astype(np.float32)
                cat_encoded_parts.append(encoded)
            if cat_encoded_parts:
                parts.append(np.column_stack(cat_encoded_parts))

        if self.num_cols:
            num_df = X[self.num_cols].apply(pd.to_numeric, errors="coerce")
            if self.medians is not None:
                num_arr = num_df.fillna(self.medians).fillna(0.0).to_numpy(dtype=np.float32)
            else:
                num_arr = num_df.fillna(0.0).to_numpy(dtype=np.float32)
            parts.append(num_arr)

        if not parts:
            raise ValueError("No valid feature columns found after dropping ID/time/target columns.")

        if len(parts) == 1:
            return parts[0]
        return np.hstack(parts)

    def fit(self, labeled_df: pd.DataFrame, unlabeled_df: pd.DataFrame | None = None):
        if "isFraud" not in labeled_df.columns:
            raise ValueError("labeled_df must contain the 'isFraud' column.")
        y = labeled_df["isFraud"].to_numpy(dtype=int)
        X = self._prepare_features(labeled_df, fit=True)

        pos_count = np.sum(y == 1)
        neg_count = np.sum(y == 0)
        swp = neg_count / pos_count if pos_count > 0 else 1.0

        self.model = XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=swp,
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=42,
            verbosity=0,  # fixed: was -1, outside valid [0,3] range
        )
        self.model.fit(X, y)
        return self

    def predict(self, X_df: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Call fit() before predict().")
        X = self._prepare_features(X_df, fit=False)
        probs = np.asarray(self.model.predict_proba(X)[:, 1], dtype=np.float64).ravel()
        return np.clip(probs, 0.0, 1.0)


# Minimal interface verification (synthetic, no CSV loading)
if __name__ == "__main__":
    import sys
    # Create a tiny synthetic labeled dataset matching IEEE-CIS feature shapes
    np.random.seed(42)
    n = 500
    synthetic = pd.DataFrame({
        "TransactionID": range(n),
        "TransactionDT": np.random.uniform(0, 86400, n),
        "isFraud": np.random.randint(0, 2, n),
        "cat1": np.random.choice(["A", "B", "C", "D"], n),
        "cat2": np.random.choice(["X", "Y"], n),
        "num1": np.random.exponential(1, n),
        "num2": np.random.normal(0, 1, n),
    })
    # Drop ID/time/target for features
    train_df = synthetic.copy()
    y = train_df.pop("isFraud")
    train_df.pop("TransactionID", None)
    train_df.pop("TransactionDT", None)

    agent = FraudAgent()
    agent.fit(train_df, unlabeled_df=None)
    preds = agent.predict(train_df)
    assert preds.ndim == 1 and len(preds) == n
    assert np.isfinite(preds).all()
    assert (preds >= 0.0).all() and (preds <= 1.0).all()
    print("[PASS] Synthetic interface check passed.")
    print(f"[INFO] Sample PR-AUC proxy on synthetic: {float(__import__('sklearn.metrics').average_precision_score(y, preds)):.4f}")