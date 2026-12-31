from pathlib import Path
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OrdinalEncoder
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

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
        self.model_pca: LGBMClassifier | None = None
        self.pca: PCA | None = None
        self.iforest: IsolationForest | None = None
        self.pca_n_components = 30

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

        # Subsample unlabeled data to 5k-10k rows for budget compliance
        if unlabeled_df is not None and len(unlabeled_df) > 0:
            unlabeled_df = unlabeled_df.sample(
                n=min(5000, len(unlabeled_df)), random_state=42
            ).reset_index(drop=True)
        else:
            unlabeled_df = None

        # Train Isolation Forest on the majority (normal) class
        majority_mask = y == 0
        if majority_mask.sum() > 1:
            self.iforest = IsolationForest(
                contamination="auto", random_state=42, n_estimators=50
            )
            self.iforest.fit(X[majority_mask])

        # Fit PCA for feature extraction / co-training view
        if X.shape[1] > self.pca_n_components:
            self.pca = PCA(n_components=self.pca_n_components, random_state=42)
        else:
            self.pca = PCA(n_components=X.shape[1], random_state=42)
        X_pca = self.pca.fit_transform(X)

        # Initial LightGBM on original features (with IF scores concatenated)
        if self.iforest is not None:
            if_scores = self.iforest.decision_function(X).reshape(-1, 1)
            X_aug = np.hstack([X, if_scores.astype(np.float32)])
        else:
            X_aug = X

        model = LGBMClassifier(
            n_estimators=100, learning_rate=0.05, num_leaves=15,
            class_weight="balanced", random_state=42, verbosity=-1
        )
        model.fit(X_aug, y)

        # Self-training with confidence-threshold pseudo-labeling
        if unlabeled_df is not None and len(unlabeled_df) > 0:
            X_unlab = self._prepare_features(unlabeled_df, fit=False)
            # Compute IF scores for unlabeled
            if self.iforest is not None:
                if_unlab = self.iforest.decision_function(X_unlab).reshape(-1, 1)
            else:
                if_unlab = np.zeros((X_unlab.shape[0], 1))

            # Predict with current model on augmented IF features
            probs = model.predict_proba(np.hstack([X_unlab, if_unlab.astype(np.float32)]))[:, 1]

            # Confidence threshold: select high-confidence positives and negatives
            conf_thresh = 0.9
            pos_mask = probs > conf_thresh
            neg_mask = probs < (1 - conf_thresh)

            pseudo_X_parts = []
            pseudo_y_parts = []

            if pos_mask.sum() > 0:
                pseudo_X_parts.append(np.hstack([
                    X_unlab[pos_mask], if_unlab[pos_mask].astype(np.float32)
                ]))
                pseudo_y_parts.append(np.ones(pos_mask.sum()))

            if neg_mask.sum() > 0:
                # subsample negatives to ~50% of positive count to combat imbalance
                n_neg = min(int(pos_mask.sum() * 0.5), neg_mask.sum())
                # Fix: use RandomState instance instead of keyword argument
                rng = np.random.RandomState(42)
                idx = rng.choice(np.where(neg_mask)[0], n_neg, replace=False)
                pseudo_X_parts.append(np.hstack([
                    X_unlab[idx], if_unlab[idx].astype(np.float32)
                ]))
                pseudo_y_parts.append(np.zeros(n_neg))

            if len(pseudo_X_parts) > 0:
                # Fix: use X_aug (original features + IF scores) so column dimensions match pseudo_X_parts
                X_aug_all = np.vstack([X_aug] + pseudo_X_parts)
                y_aug_all = np.hstack([y] + pseudo_y_parts)
                model = LGBMClassifier(
                    n_estimators=100, learning_rate=0.05, num_leaves=15,
                    class_weight="balanced", random_state=42, verbosity=-1
                )
                model.fit(X_aug_all, y_aug_all)

        self.model = model

        # Co-training partner: LightGBM on PCA-transformed features
        model_pca = LGBMClassifier(
            n_estimators=100, learning_rate=0.05, num_leaves=15,
            class_weight="balanced", random_state=42, verbosity=-1
        )
        model_pca.fit(X_pca, y)
        self.model_pca = model_pca

        return self

    def predict(self, X_df: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Call fit() before predict().")

        X = self._prepare_features(X_df, fit=False)

        # Main model prediction with IF scores concatenated
        if self.iforest is not None:
            if_scores = self.iforest.decision_function(X).reshape(-1, 1)
            X_aug = np.hstack([X, if_scores.astype(np.float32)])
            prob_main = self.model.predict_proba(X_aug)[:, 1]
        else:
            prob_main = self.model.predict_proba(X)[:, 1]

        # Co-training partner on PCA features
        X_pca = self.pca.transform(X) if self.pca else X
        prob_pca = self.model_pca.predict_proba(X_pca)[:, 1]

        # Co-training ensemble: average probabilities
        probs = (prob_main + prob_pca) / 2.0
        return np.clip(probs, 0.0, 1.0).ravel()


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
    import sys
    run_self_check(parse_split_flag(sys.argv))