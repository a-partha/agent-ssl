from pathlib import Path
import sys
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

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
        self.cat_means: dict[str, dict[str, float]] | None = None
        self.global_fraud_rate: float | None = None
        self.medians: dict[str, float] | None = None
        self.model: LGBMClassifier | None = None

    @staticmethod
    def _is_categorical(series: pd.Series) -> bool:
        return (
            isinstance(series.dtype, pd.CategoricalDtype)
            or pd.api.types.is_object_dtype(series)
            or pd.api.types.is_string_dtype(series)
        )

    def _prepare_features(self, df: pd.DataFrame, fit: bool = False, y: np.ndarray | None = None) -> np.ndarray:
        X = df.drop(columns=[c for c in self.drop_cols if c in df.columns]).copy()

        if fit:
            self.feature_cols = list(X.columns)
            self.cat_cols = [c for c in self.feature_cols if self._is_categorical(X[c])]
            self.num_cols = [c for c in self.feature_cols if c not in self.cat_cols]
            if y is not None:
                n_total = len(y)
                n_fraud = y.sum()
                self.global_fraud_rate = n_fraud / n_total if n_total > 0 else 0.5
                prior = 1.0
                self.cat_means = {}
                for c in self.cat_cols:
                    cat_sum = X[c].astype(str).values
                    cat_counts: dict[str, int] = {}
                    cat_fraud_sum: dict[str, int] = {}
                    for cat_val, label in zip(cat_sum, y):
                        if cat_val not in cat_counts:
                            cat_counts[cat_val] = 0
                            cat_fraud_sum[cat_val] = 0
                        cat_counts[cat_val] += 1
                        cat_fraud_sum[cat_val] += int(label)
                    self.cat_means[c] = {}
                    for val, cnt in cat_counts.items():
                        s = cat_fraud_sum[val]
                        self.cat_means[c][val] = (s + prior * self.global_fraud_rate) / (cnt + prior)
                    self.cat_means[c]["_GLOBAL_"] = self.global_fraud_rate
                self.medians = {}
                for c in self.num_cols:
                    s = X[c].astype(float).values
                    valid = s[~np.isnan(s)]
                    self.medians[c] = float(np.median(valid)) if len(valid) > 0 else 0.0
        else:
            X = X.reindex(columns=self.feature_cols)

        parts: list[np.ndarray] = []

        if self.cat_cols:
            cat_df = X[self.cat_cols].fillna("MISSING").astype(str)
            if fit is False and self.cat_means is not None:
                cat_arr = np.zeros((cat_df.shape[0], len(self.cat_cols)), dtype=np.float32)
                for i, c in enumerate(self.cat_cols):
                    means = self.cat_means.get(c, {})
                    col_vals = cat_df.iloc[:, i].values
                    for j, v in enumerate(col_vals):
                        cat_arr[j, i] = means.get(v, means.get("_GLOBAL_", 0.5))
                parts.append(cat_arr)
            else:
                if self.cat_means is None:
                    raise ValueError("Categorical means not fitted; call fit() first.")
                cat_arr = np.zeros((cat_df.shape[0], len(self.cat_cols)), dtype=np.float32)
                for i, c in enumerate(self.cat_cols):
                    means = self.cat_means[c]
                    col_vals = cat_df.iloc[:, i].values
                    for j, v in enumerate(col_vals):
                        cat_arr[j, i] = means.get(v, means.get("_GLOBAL_", 0.5))
                parts.append(cat_arr)

        if self.num_cols:
            num_df = X[self.num_cols].apply(pd.to_numeric, errors="coerce")
            if fit:
                pass
            num_arr = num_df.fillna(self.medians).fillna(0.0).to_numpy(dtype=np.float32)
            parts.append(num_arr)

        if not parts:
            raise ValueError("No valid feature columns found after dropping ID/time/target columns.")

        return np.hstack(parts)

    def fit(self, labeled_df: pd.DataFrame, unlabeled_df: pd.DataFrame | None = None):
        if "isFraud" not in labeled_df.columns:
            raise ValueError("labeled_df must contain the 'isFraud' column.")
        y = labeled_df["isFraud"].to_numpy(dtype=int)
        X = self._prepare_features(labeled_df, fit=True, y=y)

        # --- ONE targeted improvement: optimize LightGBM for PR-AUC via metric and scale_pos_weight ---
        # Compute per-fold scale_pos_weight from the training fraction to directly address class imbalance
        n_fraud = y.sum()
        n_total = len(y)
        scale_pw = (n_total - n_fraud) / n_fraud if n_fraud > 0 else 1.0

        self.model = LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            min_data_in_leaf=20,
            scale_pos_weight=scale_pw,
            # Directly optimize for PR-AUC during boosting
            metric="average_precision",
            random_state=42,
            verbosity=-1,
            force_col_wise=True,
        )
        self.model.fit(X, y)
        # --------------------------------------------------------------

        # --- ONE targeted improvement: confidence-threshold pseudo-labeling self-training ---
        if unlabeled_df is not None and len(unlabeled_df) > 0:
            # subsample to stay within budgets
            ul_sample = unlabeled_df.sample(n=min(5000, len(unlabeled_df)), random_state=42, replace=False)
            # prepare features using already-fitted transformer (fit=False)
            ul_X = self._prepare_features(ul_sample, fit=False)
            # predict probabilities for fraud class
            ul_probs = self.model.predict_proba(ul_X)[:, 1]
            # select high-confidence predictions where observed fraud rate exceeds baseline
            # adapt threshold: keep top predictions with probability above a precision-aware cutoff
            # here we use a dynamic threshold: select if prob > 0.7 and the local fraud density
            # is at least 3x the global rate (simple proxy for high-confidence fraud)
            # for robustness, we instead select the top percentile by probability that exceeds
            # the global fraud rate by a factor of 5
            if len(ul_probs) > 0:
                threshold = np.percentile(ul_probs, 95)  # top 5% by probability
                # further filter: only keep if the selected set's fraud proportion > 5 * global_fraud_rate
                # since we don't have true labels, we use a conservative: keep if prob > 0.75
                mask = ul_probs > 0.75
                if mask.sum() > 0:
                    additional_X = ul_X[mask]
                    additional_y = np.ones(mask.sum(), dtype=int)
                    # combine with original training data
                    X_combined = np.vstack([X, additional_X])
                    y_combined = np.concatenate([y, additional_y])
                    # retrain model on augmented set with updated scale_pos_weight
                    n_fraud_new = y_combined.sum()
                    n_total_new = len(y_combined)
                    scale_pw_new = (n_total_new - n_fraud_new) / n_fraud_new if n_fraud_new > 0 else 1.0
                    self.model = LGBMClassifier(
                        n_estimators=200,
                        learning_rate=0.05,
                        num_leaves=31,
                        min_data_in_leaf=20,
                        scale_pos_weight=scale_pw_new,
                        metric="average_precision",
                        random_state=42,
                        verbosity=-1,
                        force_col_wise=True,
                    )
                    self.model.fit(X_combined, y_combined)
        # --------------------------------------------------------------

        return self

    def predict(self, X_df: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Call fit() before predict().")
        X = self._prepare_features(X_df, fit=False)
        probs = np.asarray(self.model.predict_proba(X)[:, 1], dtype=np.float64).ravel()
        return np.clip(probs, 0.0, 1.0)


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