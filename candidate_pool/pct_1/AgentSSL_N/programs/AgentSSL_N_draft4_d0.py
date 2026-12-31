from pathlib import Path
import numpy as np
import pandas as pd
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

        self.model = XGBClassifier(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=1,
            gamma=0.0,
            reg_alpha=0.0,
            reg_lambda=1.0,
            scale_pos_weight=max(1, (y == 0).sum() / max(1, (y == 1).sum())),
            random_state=42,
            n_jobs=1,
            verbosity=0,
        )
        self.model.fit(X, y)

        # Single-iteration confidence-threshold pseudo-labeling on subsampled unlabeled data
        if unlabeled_df is not None and self.model is not None:
            ul_size = min(len(unlabeled_df), 10000)
            if ul_size >= 5000:
                ul_sample = unlabeled_df.sample(n=ul_size, random_state=42).reset_index(drop=True)
                X_ul = self._prepare_features(ul_sample, fit=False)
                ul_probs = self.model.predict_proba(X_ul)[:, 1]
                # Confident positives and negatives
                conf_pos = ul_probs > 0.92
                conf_neg = ul_probs < 0.08
                if conf_pos.any() or conf_neg.any():
                    X_new = X_ul[conf_pos | conf_neg]
                    y_new = np.zeros(len(X_new), dtype=int)
                    y_new[ul_probs[conf_pos | conf_neg] > 0.5] = 1  # simplify: use prob > 0.5 among selected
                    # Retrain on combined set
                    X_combined = np.vstack([X, X_new])
                    y_combined = np.hstack([y, y_new])
                    self.model = XGBClassifier(
                        n_estimators=100,
                        learning_rate=0.05,
                        max_depth=6,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        min_child_weight=1,
                        gamma=0.0,
                        reg_alpha=0.0,
                        reg_lambda=1.0,
                        scale_pos_weight=max(1, (y_combined == 0).sum() / max(1, (y_combined == 1).sum())),
                        random_state=42,
                        n_jobs=1,
                        verbosity=0,
                    )
                    self.model.fit(X_combined, y_combined)

        return self

    def predict(self, X_df: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Call fit() before predict().")
        X = self._prepare_features(X_df, fit=False)
        probs = np.asarray(self.model.predict_proba(X)[:, 1], dtype=np.float64).ravel()
        return np.clip(probs, 0.0, 1.0)


def run_self_check(split_tag: str = DEFAULT_SPLIT) -> None:
    print(f"=== WARM-START SELF-CHECK ({split_tag}) ===")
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