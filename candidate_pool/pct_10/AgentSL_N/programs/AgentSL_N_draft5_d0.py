import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier


class FraudAgent:
    def __init__(self):
        self.drop_cols = ["TransactionID", "TransactionDT", "isFraud"]
        self.feature_cols: list[str] = []
        self.cat_cols: list[str] = []
        self.medians: pd.Series | None = None
        self.cat_vocab: dict[str, set] | None = None
        self.model = None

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
        else:
            X = X.reindex(columns=self.feature_cols)

        # Categorical columns: enforce category dtype with known vocabulary
        if self.cat_cols:
            if fit:
                self.cat_vocab = {}
                for c in self.cat_cols:
                    self.cat_vocab[c] = set(X[c].astype(str).unique())
            for c in self.cat_cols:
                X[c] = X[c].fillna("MISSING")
                if not fit:
                    X[c] = X[c].where(X[c].isin(self.cat_vocab[c]), "MISSING")
                X[c] = X[c].astype("category")

        # Numeric columns: median imputation (fit) then fill
        num_cols = [c for c in self.feature_cols if c not in self.cat_cols]
        if num_cols:
            if fit:
                self.medians = X[num_cols].median()
            X[num_cols] = X[num_cols].fillna(self.medians).fillna(0.0)

        return X

    def fit(self, labeled_df: pd.DataFrame, unlabeled_df=None):
        if "isFraud" not in labeled_df.columns:
            raise ValueError("labeled_df must contain the 'isFraud' column.")
        y = labeled_df["isFraud"].to_numpy(dtype=int)
        X = self._prepare_features(labeled_df, fit=True)

        self.model = LGBMClassifier(
            n_estimators=100,
            learning_rate=0.05,
            num_leaves=31,
            min_data_in_leaf=30,
            lambda_l1=0.1,
            lambda_l2=0.2,
            objective="binary",
            is_unbalance=True,
            verbose=-1,
        )
        self.model.fit(X, y, categorical_feature=self.cat_cols)
        return self

    def predict(self, X_df: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Call fit() before predict().")
        X = self._prepare_features(X_df, fit=False)
        probs = np.asarray(self.model.predict_proba(X)[:, 1], dtype=np.float64).ravel()
        return np.clip(probs, 0.0, 1.0)