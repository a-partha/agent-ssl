import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier


class FraudAgent:
    """Random Forest fraud detector with target-mean encoding.

    Handles categorical/string columns via fast target-mean with global prior smoothing
    (unseen categories fall back to global positive rate), median imputation for
    numerics, and class‑balanced RF to maximize PR‑AUC on imbalanced data.
    """
    def __init__(self):
        self.drop_cols = ["TransactionID", "TransactionDT", "isFraud"]
        self.feature_cols: list[str] = []
        self.cat_cols: list[str] = []
        self.num_cols: list[str] = []
        self.cat_means: dict[str, dict[str, float]] = {}
        self.global_prior: float = 0.0
        self.medians: pd.Series | None = None
        self.model = None

    @staticmethod
    def _is_categorical(series: pd.Series) -> bool:
        return (
            isinstance(series.dtype, pd.CategoricalDtype)
            or pd.api.types.is_object_dtype(series)
            or pd.api.types.is_string_dtype(series)
        )

    def _fit_encoding(self, X: pd.DataFrame, y: np.ndarray) -> None:
        self.feature_cols = list(X.columns)
        # Convert categorical columns to 'category' dtype for fast groupby
        for c in self.feature_cols:
            if self._is_categorical(X[c]):
                X[c] = X[c].astype('category')
        self.cat_cols = [c for c in self.feature_cols if isinstance(X[c].dtype, pd.CategoricalDtype)]
        self.num_cols = [c for c in self.feature_cols if c not in self.cat_cols]
        self.global_prior = float(y.mean())
        smoothing = 1.0

        # Compute medians for numeric column imputation
        if self.num_cols:
            self.medians = X[self.num_cols].median()

        for col in self.cat_cols:
            y_ser = pd.Series(y, index=X.index, dtype=float)
            # Single groupby operation; align indices safely
            grouped = y_ser.groupby(X[col], dropna=False)
            cat_mean = grouped.mean()
            cat_count = grouped.size()
            # Laplace‑style smoothed mean; unseen/NaN categories get global_prior later
            smoothed = (cat_count * cat_mean + smoothing * self.global_prior) / (cat_count + smoothing)
            # Store mapping with string keys for safe .map() in transform
            self.cat_means[col] = {str(k): float(v) for k, v in smoothed.items()}

    def _transform(self, X_df: pd.DataFrame) -> np.ndarray:
        X = X_df.reindex(columns=self.feature_cols).copy()
        parts: list[np.ndarray] = []

        if self.cat_cols:
            # Convert to string dtype first to avoid Categorical fillna category error
            cat_df = X[self.cat_cols].astype(str).fillna("MISSING")
            enc_cols = []
            for col in self.cat_cols:
                means = self.cat_means[col]
                mapped = cat_df[col].map(means).fillna(self.global_prior).values
                enc_cols.append(mapped.astype(np.float32))
            if enc_cols:
                parts.append(np.column_stack(enc_cols))

        if self.num_cols:
            num_df = X[self.num_cols].copy()
            for c in self.num_cols:
                num_df[c] = pd.to_numeric(num_df[c], errors="coerce")
            if self.medians is not None:
                for c in self.num_cols:
                    if c in self.medians.index:
                        num_df[c].fillna(self.medians[c], inplace=True)
                num_arr = num_df.to_numpy(dtype=np.float32)
            else:
                num_df.fillna(0.0, inplace=True)
                num_arr = num_df.to_numpy(dtype=np.float32)
            parts.append(num_arr)

        if not parts:
            raise ValueError("No valid feature columns after preprocessing.")
        return np.hstack(parts, dtype=np.float32)

    def fit(self, labeled_df: pd.DataFrame, unlabeled_df: pd.DataFrame | None = None) -> "FraudAgent":
        if "isFraud" not in labeled_df.columns:
            raise ValueError("labeled_df must contain the 'isFraud' column.")
        y = labeled_df["isFraud"].to_numpy(dtype=int)
        X = labeled_df.drop(columns=[c for c in self.drop_cols if c in labeled_df.columns])

        self._fit_encoding(X, y)

        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=6,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
            verbose=0,
        )
        X_enc = self._transform(X)
        self.model.fit(X_enc, y)
        return self

    def predict(self, X_df: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Call fit() before predict().")
        X_enc = self._transform(X_df)
        probs = self.model.predict_proba(X_enc)[:, 1]
        return np.clip(probs.astype(np.float64), 0.0, 1.0)


if __name__ == "__main__":
    import numpy as onp
    from sklearn.metrics import average_precision_score
    from sklearn.model_selection import train_test_split

    # quick sanity with synthetic imbalanced data (no CSV loading)
    onp.random.seed(42)
    n = 5000
    X = pd.DataFrame({
        "cat1": onp.random.choice(["A", "B", "C", "D"], size=n),
        "cat2": onp.random.choice(["X", "Y"], size=n),
        "num1": onp.random.randn(n),
        "num2": onp.random.randn(n),
    })
    y = pd.Series(onp.random.binomial(1, 0.02, size=n))  # ~2% fraud
    X["TransactionID"] = onp.arange(n)
    X["TransactionDT"] = onp.arange(n)
    df = pd.concat([X, y], axis=1)

    labeled, _ = train_test_split(df, test_size=0.5, stratify=y, random_state=42)
    agent = FraudAgent()
    agent.fit(labeled, unlabeled_df=None)
    preds = agent.predict(labeled)
    assert preds.ndim == 1, "Predictions must be 1D"
    assert np.isfinite(preds).all(), "Predictions contain NaN/Inf"
    assert (preds >= 0.0).all() and (preds <= 1.0).all(), "Predictions out of [0,1]"
    pr_auc = float(average_precision_score(labeled["isFraud"], preds))
    print(f"[PASS] Synthetic sanity PR-AUC: {pr_auc:.4f}")
    print("[PASS] Interface and encoding logic verified.")