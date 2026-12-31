import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split, StratifiedKFold

DEFAULT_SPLIT = "pct_1"
VALID_SPLITS = {"pct_1", "pct_10"}


class FraudAgent:
    def __init__(self):
        self.drop_cols = ["TransactionID", "TransactionDT", "isFraud"]
        self.feature_cols: list[str] = []
        self.cat_cols: list[str] = []
        self.num_cols: list[str] = []
        self.model: LGBMClassifier | None = None
        self.cat_categories: dict[str, list[str]] = {}
        self.medians: pd.Series | None = None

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
            self.cat_categories = {}

        # Numerical columns: coerce, impute with median (train) / stored median (infer)
        if self.num_cols:
            num_df = X[self.num_cols].apply(pd.to_numeric, errors="coerce")
            if fit:
                self.medians = num_df.median()
            num_arr = num_df.fillna(self.medians).fillna(0.0)
            X[self.num_cols] = num_arr

        # Categorical columns: fill NaN, convert to category dtype with safe handling
        if self.cat_cols:
            cat_df = X[self.cat_cols].fillna("MISSING").astype(str)
            if fit:
                # Build category vocabulary from training data; add MISSING token
                for c in self.cat_cols:
                    uniq = sorted(cat_df[c].unique().tolist())
                    if "MISSING" not in uniq:
                        uniq.append("MISSING")
                    self.cat_categories[c] = uniq
                # Apply categories per column
                for c in self.cat_cols:
                    cat_df[c] = cat_df[c].astype(
                        pd.CategoricalDtype(categories=self.cat_categories[c], ordered=False)
                    )
            else:
                # Only keep categories seen in training; unseen become "MISSING"
                for c in self.cat_cols:
                    existing = self.cat_categories.get(c, [])
                    mask = ~cat_df[c].isin(existing)
                    cat_df.loc[mask, c] = "MISSING"
                    # Re-apply category dtype to enforce the final set (including MISSING)
                    if "MISSING" not in existing:
                        existing = existing + ["MISSING"]
                    cat_df[c] = cat_df[c].astype(
                        pd.CategoricalDtype(categories=existing, ordered=False)
                    )
            X[self.cat_cols] = cat_df

        return X

    def _get_train_categories(self, col_name: str) -> list[str]:
        return self.cat_categories.get(col_name, [])

    def fit(self, labeled_df: pd.DataFrame, unlabeled_df: pd.DataFrame | None = None):
        if "isFraud" not in labeled_df.columns:
            raise ValueError("labeled_df must contain the 'isFraud' column.")
        y = labeled_df["isFraud"].to_numpy(dtype=int)
        X = self._prepare_features(labeled_df, fit=True)

        pos = y.sum()
        neg = len(y) - pos
        sw = neg / pos if pos > 0 else 1.0

        self.model = LGBMClassifier(
            objective="binary",
            metric="average_precision",
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            max_depth=-1,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=sw,
            random_state=42,
            verbosity=-1,
        )
        # LightGBM native categoricals: pass column names that are category dtype
        self.model.fit(
            X,
            y,
            categorical_feature=self.cat_cols,
        )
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