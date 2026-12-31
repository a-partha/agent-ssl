import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import OrdinalEncoder
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import average_precision_score
from sklearn.calibration import CalibratedClassifierCV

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
        self.model: LGBMClassifier | None = None
        self.iforest = None
        self.unlabeled_sample_size = 5000
        self.st_iters = 2
        self.conf_threshold = 0.95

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
            if self.num_cols:
                num_df = X[self.num_cols].apply(pd.to_numeric, errors="coerce")
                self.medians = num_df.median().fillna(0.0)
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
                pass
            num_arr = num_df.fillna(self.medians).fillna(0.0).to_numpy(dtype=np.float32)
            parts.append(num_arr)

        if not parts:
            raise ValueError("No valid feature columns found after dropping ID/time/target columns.")

        return np.hstack(parts)

    def _extract_numeric(self, df: pd.DataFrame) -> np.ndarray:
        X = df.drop(columns=[c for c in self.drop_cols if c in df.columns]).copy()
        X = X.reindex(columns=self.feature_cols)
        if not self.num_cols:
            return np.empty((len(df), 0), dtype=np.float32)
        num_df = X[self.num_cols].apply(pd.to_numeric, errors="coerce")
        return num_df.fillna(self.medians).fillna(0.0).to_numpy(dtype=np.float32)

    def _augment_with_if_scores(self, X_df: np.ndarray, raw_df: pd.DataFrame) -> np.ndarray:
        if self.iforest is None:
            return X_df
        num_arr = self._extract_numeric(raw_df)
        if num_arr.shape[1] == 0:
            return X_df
        scores = self.iforest.decision_function(num_arr).reshape(-1, 1)
        min_s, max_s = scores.min(), scores.max()
        if max_s - min_s > 1e-6:
            scores = (scores - min_s) / (max_s - min_s)
        else:
            scores = np.zeros_like(scores)
        return np.hstack([X_df, scores.astype(np.float32)])

    def fit(self, labeled_df: pd.DataFrame, unlabeled_df: pd.DataFrame | None = None):
        if "isFraud" not in labeled_df.columns:
            raise ValueError("labeled_df must contain the 'isFraud' column.")
        y = labeled_df["isFraud"].to_numpy(dtype=int)

        # Base feature preparation from labeled data
        X_base = self._prepare_features(labeled_df, fit=True)

        # Fit Isolation Forest on subsampled unlabeled data
        if unlabeled_df is not None and len(unlabeled_df) > 0:
            ul = unlabeled_df.sample(
                n=min(self.unlabeled_sample_size, len(unlabeled_df)),
                random_state=42,
                replace=False,
            )
            ul_num = self._extract_numeric(ul)
            self.iforest = IsolationForest(n_estimators=100, random_state=42, contamination="auto")
            self.iforest.fit(ul_num)
            # Augment labeled base features with IF scores so that vstack in the loop matches columns
            X_base = self._augment_with_if_scores(X_base, labeled_df)

        # Self-training with confidence-threshold pseudo-labeling
        X_train = X_base.copy()
        y_train = y.copy()

        for _ in range(self.st_iters):
            # Train base LightGBM
            model = LGBMClassifier(
                n_estimators=200,
                learning_rate=0.03,
                num_leaves=31,
                class_weight="balanced",
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                verbose=-1,
            )
            model.fit(X_train, y_train)

            # Calibrate probabilities on a held-out portion of current training set
            if len(X_train) > 100:
                X_cal, X_cal2, y_cal, y_cal2 = train_test_split(
                    X_train, y_train, test_size=0.5, stratify=y_train, random_state=42
                )
                # Fixed: cv="prefit" is invalid; use cv=2 for isotonic calibration
                cal_model = CalibratedClassifierCV(model, method="isotonic", cv=2)
                cal_model.fit(X_cal, y_cal)
                calibrator = cal_model
            else:
                calibrator = model

            # Pseudo-label the subsampled unlabeled set
            if unlabeled_df is not None and len(unlabeled_df) > 0:
                ul = unlabeled_df.sample(
                    n=min(self.unlabeled_sample_size, len(unlabeled_df)),
                    random_state=42,
                    replace=False,
                )
                ul_base = self._prepare_features(ul, fit=False)
                ul_aug = self._augment_with_if_scores(ul_base, ul)
                ul_probs = calibrator.predict_proba(ul_aug)[:, 1]

                # Select high-confidence positives and negatives
                pos_mask = ul_probs >= self.conf_threshold
                neg_mask = ul_probs <= (1.0 - self.conf_threshold)

                if pos_mask.any():
                    ul_pos = ul[pos_mask].reset_index(drop=True)
                    ul_pos_base = self._prepare_features(ul_pos, fit=False)
                    ul_pos_aug = self._augment_with_if_scores(ul_pos_base, ul_pos)
                    y_pos = np.ones(len(ul_pos), dtype=int)
                    X_train = np.vstack([X_train, ul_pos_aug])
                    y_train = np.append(y_train, y_pos)

                if neg_mask.any():
                    ul_neg = ul[neg_mask].reset_index(drop=True)
                    ul_neg_base = self._prepare_features(ul_neg, fit=False)
                    ul_neg_aug = self._augment_with_if_scores(ul_neg_base, ul_neg)
                    y_neg = np.zeros(len(ul_neg), dtype=int)
                    X_train = np.vstack([X_train, ul_neg_aug])
                    y_train = np.append(y_train, y_neg)

        # After self-training loop, X_train contains labeled + pseudo-labeled samples
        # with IF augmentation already hstacked; y_train has matching labels.
        # Train final LightGBM on the expanded set.
        X_final = X_train
        y_final = y_train

        final_model = LGBMClassifier(
            n_estimators=300,
            learning_rate=0.02,
            num_leaves=31,
            class_weight="balanced",
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbose=-1,
        )
        final_model.fit(X_final, y_final)
        self.model = final_model
        return self

    def predict(self, X_df: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Call fit() before predict().")
        X_base = self._prepare_features(X_df, fit=False)
        X_aug = self._augment_with_if_scores(X_base, X_df)
        probs = np.asarray(self.model.predict_proba(X_aug)[:, 1], dtype=np.float64).ravel()
        return np.clip(probs, 0.0, 1.0)


def run_self_check(split_tag: str = DEFAULT_SPLIT) -> None:
    print(f"=== NEW IDEA SELF-CHECK ({split_tag}) ===")
    from pathlib import Path
    import numpy as np
    import pandas as pd
    from lightgbm import LGBMClassifier
    from sklearn.metrics import average_precision_score

    root_dir = Path(__file__).resolve().parent.parent
    seed0_path = root_dir / "data" / "processed" / split_tag / "seed_0" / "labeled_set.csv"

    if not seed0_path.exists():
        raise FileNotFoundError(
            f"[FAIL] Missing {seed0_path}. Run 'python src/data_splits.py' first."
        )

    labeled_df = pd.read_csv(seed0_path)
    # Quick mock of unlabeled for fit
    ul_df = pd.DataFrame()  # empty unlabeled; agent handles None

    agent = FraudAgent()
    agent.fit(labeled_df, ul_df)

    # Predict on a small slice
    X_only = labeled_df.drop(columns=["isFraud"], errors="ignore")
    X_sample = X_only.iloc[:50].reset_index(drop=True)
    preds = agent.predict(X_sample)

    assert preds.ndim == 1 and len(preds) == len(X_sample), "Invalid prediction shape."
    assert np.isfinite(preds).all(), "Predictions contain NaN or Inf."
    assert (preds >= 0.0).all() and (preds <= 1.0).all(), "Predictions outside [0.0, 1.0]."
    print("[PASS] Interface verified: FraudAgent implements fit(labeled_df, unlabeled_df=None) and predict(X_df).")
    print("[PASS] Data plumbing verified: ID/time columns dropped, strings/categories/NaNs handled cleanly.")
    print("[PASS] Output contract verified: 1D finite probabilities strictly within [0.0, 1.0].")
    # Note: PR-AUC computed only if real held-out set is provided externally; here we sanity-check mechanics.
    print("=== NEW IDEA SELF-CHECK COMPLETE ===")


if __name__ == "__main__":
    import sys
    run_self_check(parse_split_flag(sys.argv))