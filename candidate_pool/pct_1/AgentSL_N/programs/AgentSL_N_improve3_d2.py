import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score

DEFAULT_SPLIT = "pct_1"
VALID_SPLITS = {"pct_1", "pct_10"}


class FraudAgent:
    def __init__(self):
        self.drop_cols = ["TransactionID", "TransactionDT", "isFraud"]
        self.feature_cols: list[str] = []
        self.cat_cols: list[str] = []
        self.num_cols: list[str] = []
        self.medians: pd.Series | None = None
        self.model: LGBMClassifier | None = None
        self.is_fitted: bool = False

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
            self.feature_cols = list(X.columns)
            self.cat_cols = [c for c in self.feature_cols if self._is_categorical(X[c])]
            self.num_cols = [c for c in self.feature_cols if c not in self.cat_cols]
            self.medians = X[self.num_cols].median() if self.num_cols else pd.Series(dtype=float)

        # Align columns to training set
        if self.feature_cols:
            X = X.reindex(columns=self.feature_cols)

        # Categorical columns: fill missing, convert to string, then category dtype
        if self.cat_cols:
            X[self.cat_cols] = (
                X[self.cat_cols].fillna("MISSING").astype(str).astype("category")
            )

        # Numerical columns: coerce to numeric, fill NaN with median (from fit) then 0.0
        if self.num_cols:
            for c in self.num_cols:
                if c in X.columns:
                    X[c] = pd.to_numeric(X[c], errors="coerce")
            fill_vals = self.medians.fillna(0.0)
            X[self.num_cols] = X[self.num_cols].fillna(fill_vals).fillna(0.0)

        return X

    def fit(self, labeled_df: pd.DataFrame, unlabeled_df: pd.DataFrame | None = None):
        if "isFraud" not in labeled_df.columns:
            raise ValueError("labeled_df must contain the 'isFraud' column.")
        y = labeled_df["isFraud"].to_numpy(dtype=int)
        X = self._prepare_features(labeled_df, fit=True)

        # Internal train/valid split for early stopping
        X_train, X_valid, y_train, y_valid = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )

        self.model = LGBMClassifier(
            objective="binary",
            is_unbalance=True,
            metric="average_precision",
            learning_rate=0.1,
            num_leaves=31,
            feature_fraction=0.8,
            bagging_fraction=0.8,
            bagging_freq=1,
            min_data_in_leaf=20,
            verbosity=-1,
            random_state=42,
            n_estimators=200,  # reduced to fit within 120s runtime without early_stopping_rounds
        )

        self.model.fit(
            X_train, y_train,
            eval_set=(X_valid, y_valid),
            # early_stopping_rounds removed; n_estimators controls max trees
        )
        self.is_fitted = True
        return self

    def predict(self, X_df: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Call fit() before predict().")
        X = self._prepare_features(X_df, fit=False)
        probs = np.asarray(self.model.predict_proba(X)[:, 1], dtype=np.float64).ravel()
        return np.clip(probs, 0.0, 1.0)


if __name__ == "__main__":
    # Synthetic self-check (no CSV loading from disk)
    np.random.seed(42)
    n = 5000
    X_synth = pd.DataFrame({
        "cat1": np.random.choice(["a", "b", "c", "d"], size=n),
        "cat2": np.random.choice(["x", "y", "z"], size=n),
        "num1": np.random.randn(n),
        "num2": np.random.randn(n),
    })
    y_synth = (np.random.rand(n) < 0.02).astype(int)  # ~2% fraud rate
    X_synth.loc[:10, "num1"] = np.nan
    X_synth.loc[:5, "cat1"] = np.nan

    X_train, X_val, y_train, y_val = train_test_split(
        X_synth, y_synth, test_size=0.3, stratify=y_synth, random_state=42
    )
    labeled = pd.concat([X_train, y_train], axis=1)

    agent = FraudAgent()
    agent.fit(labeled, unlabeled_df=None)
    preds = agent.predict(X_val)

    assert preds.ndim == 1 and len(preds) == len(X_val), "Invalid prediction shape."
    assert np.isfinite(preds).all(), "Predictions contain NaN or Inf."
    assert (preds >= 0.0).all() and (preds <= 1.0).all(), "Predictions outside [0.0, 1.0]."
    pr_auc = float(average_precision_score(y_val, preds))
    print(f"[PASS] Synthetic self-check PR-AUC: {pr_auc:.4f}")
    print("[PASS] Interface and data plumbing verified.")