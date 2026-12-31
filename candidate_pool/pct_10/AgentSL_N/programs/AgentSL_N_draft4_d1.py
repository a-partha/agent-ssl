from pathlib import Path
import sys
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OrdinalEncoder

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
        self.encoder: OrdinalEncoder | None = None
        self.medians: pd.Series | None = None
        self.model1: LGBMClassifier | None = None
        self.model2: XGBClassifier | None = None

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
            # log1p transform to mitigate right‑skew common in transaction amounts
            num_arr = np.log1p(num_arr)
            # Sanitize inf/nan to prevent XGBoost validation error
            num_arr = np.nan_to_num(num_arr, nan=0.0, posinf=1e3, neginf=0.0)
            parts.append(num_arr)

        if not parts:
            raise ValueError("No valid feature columns found after dropping ID/time/target columns.")

        return np.hstack(parts)

    def fit(self, labeled_df: pd.DataFrame, unlabeled_df: pd.DataFrame | None = None):
        if "isFraud" not in labeled_df.columns:
            raise ValueError("labeled_df must contain the 'isFraud' column.")
        y = labeled_df["isFraud"].to_numpy(dtype=int)
        X = self._prepare_features(labeled_df, fit=True)

        self.model1 = LGBMClassifier(
            n_estimators=100,
            learning_rate=0.03,
            num_leaves=31,
            class_weight="balanced",
            random_state=42,
            verbosity=-1,
        )
        self.model2 = XGBClassifier(
            n_estimators=100,
            learning_rate=0.03,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=max(1.0, (len(y) - y.sum()) / max(1.0, y.sum())),
            random_state=42,
            verbosity=0,
            missing=np.nan,          # <-- added: handles NaN gracefully in XGBoost
        )
        self.model1.fit(X, y)
        self.model2.fit(X, y)
        return self

    def predict(self, X_df: pd.DataFrame) -> np.ndarray:
        if self.model1 is None or self.model2 is None:
            raise RuntimeError("Call fit() before predict().")
        X = self._prepare_features(X_df, fit=False)
        p1 = np.asarray(self.model1.predict_proba(X)[:, 1], dtype=np.float64).ravel()
        p2 = np.asarray(self.model2.predict_proba(X)[:, 1], dtype=np.float64).ravel()
        return np.clip((p1 + p2) / 2.0, 0.0, 1.0)


def run_self_check(split_tag: str = DEFAULT_SPLIT) -> None:
    print(f"=== WARM-START TEMPLATE SELF-CHECK ({split_tag}) ===")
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


if __name__ == "__main__":
    run_self_check(parse_split_flag(sys.argv))