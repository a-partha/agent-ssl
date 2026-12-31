import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import OrdinalEncoder

DEFAULT_SPLIT = "pct_1"
VALID_SPLITS = {"pct_1", "pct_10"}


class FraudAgent:
    def __init__(self):
        self.drop_cols = ["TransactionID", "TransactionDT", "isFraud"]
        self.feature_cols: list[str] = []
        self.cat_cols: list[str] = []
        self.num_cols: list[str] = []
        self.encoder: OrdinalEncoder | None = None
        self.medians: pd.Series | None = None
        self.model: XGBClassifier | None = None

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
        else:
            X = X.reindex(columns=self.feature_cols)

        parts: list[np.ndarray] = []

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

        if self.num_cols:
            num_df = X[self.num_cols].apply(pd.to_numeric, errors="coerce")
            if fit:
                self.medians = num_df.median().fillna(0.0)
            num_arr = num_df.fillna(self.medians).fillna(0.0).to_numpy(dtype=np.float32)
            parts.append(num_arr)

        if not parts:
            raise ValueError("No valid feature columns found after dropping ID/time/target columns.")

        return np.hstack(parts)

    def fit(self, labeled_df: pd.DataFrame, unlabeled_df: pd.DataFrame | None = None):
        if "isFraud" not in labeled_df.columns:
            raise ValueError("labeled_df must contain the 'isFraud' column.")
        y = labeled_df["isFraud"].to_numpy(dtype=int)
        X = self._prepare_features(labeled_df, fit=True)

        pos = y.sum()
        neg = len(y) - pos
        sw = neg / pos if pos > 0 else 1.0

        self.model = XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.8,
            colsample_bytree=0.8,
            gamma=0,
            min_child_weight=1,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=42,
            verbosity=0,  # Fixed: was -1, invalid bound [0,3]
            scale_pos_weight=sw,
        )
        self.model.fit(X, y)
        return self

    def predict(self, X_df: pd.DataFrame) -> np.ndarray:
        if self.model is None:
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