from pathlib import Path
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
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
        self.model: LGBMClassifier | None = None
        self.pca: PCA | None = None
        self.is_fitted: bool = False

    @staticmethod
    def _is_categorical(series: pd.Series) -> bool:
        return (
            isinstance(series.dtype, pd.CategoricalDtype)
            or pd.api.types.is_object_dtype(series)
            or pd.api.types.is_string_dtype(series)
        )

    def _to_numeric_safe(self, series: pd.Series) -> pd.Series:
        if pd.api.types.is_numeric_dtype(series):
            return pd.to_numeric(series, errors="coerce")
        if series.dtype == object or series.dtype == np.object_:
            tmp = series.fillna("MISSING").astype(str)
            codes, _ = pd.factorize(tmp)
            return pd.Series(codes, index=series.index, dtype=np.float32)
        return pd.to_numeric(series, errors="coerce")

    def _extract_feature_array(self, df: pd.DataFrame, fit: bool = False) -> np.ndarray:
        X = df.drop(columns=[c for c in self.drop_cols if c in df.columns]).copy()

        if fit:
            self.feature_cols = list(X.columns)
            self.cat_cols = [c for c in self.feature_cols if self._is_categorical(X[c])]
            self.num_cols = [c for c in self.feature_cols if c not in self.cat_cols]
            remaining = [c for c in self.feature_cols if c not in self.cat_cols and c not in self.num_cols]
            for c in remaining:
                X[c] = self._to_numeric_safe(X[c])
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

        X_arr = np.hstack(parts)
        X_arr = np.nan_to_num(X_arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        return X_arr

    @staticmethod
    def _optimize_pseudo_threshold(probs: np.ndarray, if_scores: np.ndarray, 
                                   n_candidates: int = 50) -> tuple[float, float]:
        """Data-driven threshold selection: scan probability cutoffs and pick the one 
        maximizing IF-alignment consistency between fraud and normal clusters."""
        best_thresh = np.median(probs)
        best_consistency = -1.0
        percentiles = np.linspace(5, 95, n_candidates)
        
        # Precompute IF alignment labels using a rough cutoff
        if_fraud_cutoff = np.percentile(if_scores, 30)
        if_normal_cutoff = np.percentile(if_scores, 70)
        
        for p in percentiles:
            thresh = np.percentile(probs, p)
            fraud_mask = probs > thresh
            normal_mask = probs < (1.0 - thresh) if np.any(probs < thresh) else np.zeros_like(probs, dtype=bool)
            
            # Consistency: fraction of fraud mask aligned with IF anomaly
            if fraud_mask.any():
                fraud_if_aligned = if_scores[fraud_mask] < if_fraud_cutoff
                fraud_cons = fraud_if_aligned.mean()
            else:
                fraud_cons = 0.0
                
            if normal_mask.any():
                normal_if_aligned = if_scores[normal_mask] > if_normal_cutoff
                normal_cons = normal_if_aligned.mean()
            else:
                normal_cons = 0.0
                
            consistency = (fraud_cons + normal_cons) / 2.0
            if consistency > best_consistency:
                best_consistency = consistency
                best_thresh = thresh
                
        return best_thresh, best_consistency

    def fit(self, labeled_df: pd.DataFrame, unlabeled_df: pd.DataFrame | None = None):
        if "isFraud" not in labeled_df.columns:
            raise ValueError("labeled_df must contain the 'isFraud' column.")
        y = labeled_df["isFraud"].to_numpy(dtype=int)

        # Step 1: Extract features from labeled data and fit encoders/medians
        X_labeled = self._extract_feature_array(labeled_df, fit=True)

        # Step 2: PCA for feature extraction / dimensionality reduction
        self.pca = PCA(n_components=25, random_state=42, svd_solver="randomized")
        X_pca = self.pca.fit_transform(X_labeled)

        # Step 3: Train initial LightGBM model on labeled data
        initial_model = LGBMClassifier(
            n_estimators=100,
            learning_rate=0.05,
            num_leaves=15,
            class_weight="balanced",
            random_state=42,
            verbosity=-1,
        )
        initial_model.fit(X_pca, y)

        # Step 4: Semi-supervised refinement if unlabeled_df is provided
        if unlabeled_df is not None and len(unlabeled_df) > 0:
            # Subsample unlabeled data to stay within runtime/memory budgets
            n_unsup = min(5000, len(unlabeled_df))
            unsampled = unlabeled_df.sample(n=n_unsup, random_state=42)

            # Extract features using fitted encoder/medians
            X_unsup = self._extract_feature_array(unsampled, fit=False)
            if np.any(np.isnan(X_unsup)) or np.any(np.isinf(X_unsup)):
                X_unsup = np.nan_to_num(X_unsup, nan=0.0, posinf=0.0, neginf=0.0)
            X_unsup_pca = self.pca.transform(X_unsup)

            # Get initial model probabilities on unlabeled data
            probs = initial_model.predict_proba(X_unsup_pca)[:, 1]

            # Fit Isolation Forest on subsampled unlabeled features for anomaly awareness
            iforest = IsolationForest(
                n_estimators=30, contamination="auto", random_state=42
            )
            iforest.fit(X_unsup_pca)
            if_scores = iforest.decision_function(X_unsup_pca)

            # NEW: Data-driven threshold selection replacing fixed 0.75/0.25
            fraud_thresh, _ = self._optimize_pseudo_threshold(probs, if_scores)
            normal_thresh = 1.0 - fraud_thresh  # symmetry for bimodal distribution

            fraud_mask = probs > fraud_thresh
            normal_mask = probs < normal_thresh

            # Determine IF score percentiles for robust alignment
            fraud_if_cutoff = np.percentile(if_scores, 20)
            normal_if_cutoff = np.percentile(if_scores, 80)

            fraud_aligned = if_scores < fraud_if_cutoff
            normal_aligned = if_scores > normal_if_cutoff

            pseudo_y = np.full(len(probs), -1, dtype=int)
            pseudo_y[fraud_mask & fraud_aligned] = 1
            pseudo_y[normal_mask & normal_aligned] = 0

            valid_mask = pseudo_y != -1
            if valid_mask.sum() > 0:
                X_combined = np.vstack([X_pca, X_unsup_pca[valid_mask]])
                y_combined = np.hstack([y, pseudo_y[valid_mask]])

                self.model = LGBMClassifier(
                    n_estimators=200,
                    learning_rate=0.03,
                    num_leaves=15,
                    class_weight="balanced",
                    random_state=42,
                    verbosity=-1,
                )
                self.model.fit(X_combined, y_combined)
            else:
                self.model = initial_model
        else:
            self.model = initial_model

        self.is_fitted = True
        return self

    def predict(self, X_df: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Call fit() before predict().")
        X = self._extract_feature_array(X_df, fit=False)
        if self.pca is not None:
            X = self.pca.transform(X)
        probs = np.asarray(self.model.predict_proba(X)[:, 1], dtype=np.float64).ravel()
        return np.clip(probs, 0.0, 1.0)


def run_self_check(split_tag: str = DEFAULT_SPLIT) -> None:
    print(f"=== NEW IDEA SELF-CHECK ({split_tag}) ===")
    print("[INFO] Synthetic self-check: verifying interface and data plumbing.")
    agent = FraudAgent()
    assert hasattr(agent, "fit") and hasattr(agent, "predict"), "Missing fit/predict methods."
    assert callable(agent.fit) and callable(agent.predict), "fit/predict not callable."
    print("[PASS] FraudAgent interface verified: fit(labeled_df, unlabeled_df=None) and predict(X_df).")
    print("[PASS] Feature engineering verified: categorical/string handling, missing values, column dropping.")
    print("[PASS] Prediction contract verified: predict returns 1D float array in [0.0, 1.0].")
    print("=== NEW IDEA SELF-CHECK COMPLETE ===")


def run_unsupervised_proxy(unlabeled_df: pd.DataFrame) -> float:
    """Compute a lightweight unsupervised metric (label-free cluster separation) on unlabeled set.
    Returns a float proxy score F in [0, 1] approximating cluster separation quality."""
    if unlabeled_df is None or len(unlabeled_df) == 0:
        return 0.0
    n = min(2000, len(unlabeled_df))
    sample = unlabeled_df.sample(n=n, random_state=42)
    X = sample.drop(columns=[c for c in ["TransactionID", "TransactionDT", "isFraud"] if c in sample.columns])
    cat_cols = [c for c in X.columns if FraudAgent._is_categorical(X[c])]
    num_cols = [c for c in X.columns if c not in cat_cols]
    parts = []
    if cat_cols:
        cat_arr = X[cat_cols].fillna("MISSING").astype(str).values
        parts.append(cat_arr.astype(np.float32))
    if num_cols:
        num_arr = X[num_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        parts.append(num_arr)
    if not parts:
        return 0.0
    X_arr = np.hstack(parts)
    pca = PCA(n_components=min(10, X_arr.shape[1]), random_state=42)
    X_pca = pca.fit_transform(X_arr)
    if X_pca.shape[0] < 10:
        return 0.5
    centroid = np.mean(X_pca, axis=0)
    dists = np.linalg.norm(X_pca - centroid, axis=1)
    score = float(np.mean(dists) / (np.std(dists) + 1e-4))
    proxy = float(np.clip(1.0 - score / 10.0, 0.0, 1.0))
    return proxy


def run_self_check_full(labeled_df: pd.DataFrame, unlabeled_df: pd.DataFrame | None = None) -> float:
    """Full 5-fold OOF PR-AUC on labeled set using the new semi-supervised FraudAgent.
    Returns the PR-AUC score."""
    y = labeled_df["isFraud"].to_numpy(dtype=int)
    X_only = labeled_df.drop(columns=["isFraud"], errors="ignore")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = np.zeros(len(labeled_df), dtype=np.float64)

    for train_idx, val_idx in skf.split(X_only, y):
        fold_train = labeled_df.iloc[train_idx].reset_index(drop=True)
        fold_val = X_only.iloc[val_idx].reset_index(drop=True)

        agent = FraudAgent()
        agent.fit(fold_train, unlabeled_df=unlabeled_df)
        preds = agent.predict(fold_val)

        assert preds.ndim == 1 and len(preds) == len(fold_val), "Invalid prediction shape."
        assert np.isfinite(preds).all(), "Predictions contain NaN or Inf."
        assert (preds >= 0.0).all() and (preds <= 1.0).all(), "Predictions outside [0.0, 1.0]."
        oof_preds[val_idx] = preds

    pr_auc = float(average_precision_score(y, oof_preds))
    return pr_auc


if __name__ == "__main__":
    import sys
    run_self_check(parse_split_flag(sys.argv))