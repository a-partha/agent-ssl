import numpy as np
import pandas as pd
import xgboost as xgb


class FraudAgent:
    def __init__(self):
        self.drop_cols = ["TransactionID", "TransactionDT", "isFraud"]
        self.feature_cols: list[str] = []
        self.cat_cols: list[str] = []
        self.num_cols: list[str] = []
        self.cat_mappings: dict[str, dict] = {}
        self.num_medians: dict[str, float] = {}
        self.model: xgb.XGBClassifier | None = None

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

            # Build factorize-based mappings for categoricals (unseen -> -1 later)
            for c in self.cat_cols:
                filled = X[c].fillna("MISSING")
                codes, uniques = pd.factorize(filled)
                self.cat_mappings[c] = dict(zip(uniques, codes))

            # Compute medians for numeric columns (used at predict time)
            for c in self.num_cols:
                med = X[c].median()
                self.num_medians[c] = 0.0 if np.isnan(med) else float(med)

        else:
            # Align columns; missing columns become NaN, handled downstream
            X = X.reindex(columns=self.feature_cols)

        # ------- Categorical processing -------
        cat_parts: list[np.ndarray] = []
        if self.cat_cols:
            for c in self.cat_cols:
                filled = X[c].fillna("MISSING").astype(str)
                mapped = filled.map(self.cat_mappings[c])
                arr = mapped.to_numpy(dtype=np.float32)
                # Unseen categories map to NaN; assign -1
                arr[np.isnan(arr)] = -1.0
                cat_parts.append(arr)

        # ------- Numeric processing -------
        num_parts: list[np.ndarray] = []
        if self.num_cols:
            num_df = X[self.num_cols].apply(pd.to_numeric, errors="coerce")
            for c in self.num_cols:
                med = self.num_medians.get(c, 0.0)
                num_df[c] = num_df[c].fillna(med).fillna(0.0)
            num_parts.append(num_df.to_numpy(dtype=np.float32))

        # ------- Combine -------
        assembled: list[np.ndarray] = []
        if cat_parts:
            cat_matrix = np.column_stack(cat_parts)  # (n_samples, n_cat_cols)
            assembled.append(cat_matrix)
        if num_parts:
            assembled.append(num_parts[0])  # (n_samples, n_num_cols)
        if not assembled:
            raise ValueError("No valid feature columns found after dropping ID/time/target columns.")
        X_arr = np.hstack(assembled) if len(assembled) > 1 else assembled[0]
        return X_arr

    def fit(self, labeled_df: pd.DataFrame, unlabeled_df=None):
        if "isFraud" not in labeled_df.columns:
            raise ValueError("labeled_df must contain the 'isFraud' column.")
        y = labeled_df["isFraud"].to_numpy(dtype=int)
        X = self._prepare_features(labeled_df, fit=True)

        # Compute scale_pos_weight for class imbalance
        pos = int(y.sum())
        neg = len(y) - pos
        spw = max(1.0, neg / (pos + 1e-6))

        self.model = xgb.XGBClassifier(
            n_estimators=150,
            learning_rate=0.1,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=spw,
            objective="binary:logistic",
            eval_metric="auc",  # fixed: was "average_precision", unsupported in this XGBoost version
            tree_method="hist",
            n_jobs=1,
            random_state=42,
            verbosity=0,
        )
        self.model.fit(X, y)
        return self

    def predict(self, X_df: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Call fit() before predict().")
        X = self._prepare_features(X_df, fit=False)
        probs = np.asarray(self.model.predict_proba(X)[:, 1], dtype=np.float64).ravel()
        return np.clip(probs, 0.0, 1.0)


# Minimal sanity check (can be removed or adapted to your environment)
if __name__ == "__main__":
    import sys
    np.random.seed(42)
    n = 5000
    df = pd.DataFrame({
        "TransactionID": range(n),
        "TransactionDT": np.random.uniform(0, 1e6, n),
        "isFraud": np.random.choice([0, 1], n, p=[0.995, 0.005]),
        "ProductCD": np.random.choice(["c", "d"], n),
        "card1": np.random.uniform(0, 10000, n),
        "addr1": np.random.randint(0, 100, n),
    })
    agent = FraudAgent()
    agent.fit(df, unlabeled_df=None)
    preds = agent.predict(df)
    print(f"Predictions shape: {preds.shape}, range: [{preds.min():.4f}, {preds.max():.4f}], finite: {np.isfinite(preds).all()}")