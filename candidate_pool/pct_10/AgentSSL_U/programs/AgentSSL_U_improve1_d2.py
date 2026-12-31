import numpy as np
import pandas as pd
from sklearn.decomposition import FastICA
from sklearn.preprocessing import OrdinalEncoder
from sklearn.ensemble import IsolationForest
import xgboost


class FraudAgent:
    def __init__(self):
        self.ica = None
        self.model = None
        self.feature_medians = None
        self.oe = None
        self.iso = None

    def _preprocess(self, df, fit=False):
        """Drop irrelevant columns, impute missing values, and safely encode categoricals."""
        drop_cols = ['TransactionID', 'TransactionDT', 'isFraud']
        X = df.drop(columns=[c for c in drop_cols if c in df.columns], errors='ignore')

        num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

        X_ = X.copy()

        # Numeric: median imputation (fit on labeled, transform on SSL/predict)
        if num_cols:
            if fit:
                self.feature_medians = X_[num_cols].median()
            X_[num_cols] = X_[num_cols].fillna(
                self.feature_medians if self.feature_medians is not None else 0.0
            )

        # Categorical: fill NaN, fit OrdinalEncoder on labeled, transform safely
        if cat_cols:
            X_[cat_cols] = X_[cat_cols].fillna('-1').astype(str)
            if fit:
                self.oe = OrdinalEncoder(
                    handle_unknown='use_encoded_value', unknown_value=-1
                )
                self.oe.fit(X_[cat_cols])
            # Transform: if oe not yet fitted (e.g., first call on unlabeled before fit),
            # fit it now on the provided data so transform works.
            if self.oe is None:
                self.oe = OrdinalEncoder(
                    handle_unknown='use_encoded_value', unknown_value=-1
                )
                self.oe.fit(X_[cat_cols])
            try:
                X_[cat_cols] = self.oe.transform(X_[cat_cols])
            except Exception:
                # Fallback if something goes wrong: encode as -1
                X_[cat_cols] = '-1'

        return X_.values

    def fit(self, labeled_df, unlabeled_df=None):
        # --- Labeled preparation ---
        y = labeled_df['isFraud'].values if 'isFraud' in labeled_df.columns else np.zeros(len(labeled_df))
        X_lab = self._preprocess(labeled_df, fit=True)

        # --- ICA feature extraction (fitted on labeled only) ---
        n_components = min(20, X_lab.shape[1])
        if n_components > 0 and X_lab.shape[1] > 0:
            self.ica = FastICA(
                n_components=n_components, random_state=42, max_iter=200
            )
            X_lab_ica = self.ica.fit_transform(X_lab)
        else:
            X_lab_ica = X_lab

        # --- Automatic scale_pos_weight for severe class imbalance ---
        pos_rate = y.sum() / len(y) if len(y) > 0 else 0.5
        scale_w = max(1.0, (1.0 - pos_rate) / pos_rate) if pos_rate > 0 else 1.0

        # --- Base XGBoost on labeled ICA features ---
        dtrain = xgboost.DMatrix(X_lab_ica, label=y)
        params = {
            'objective': 'binary:logistic',
            'max_depth': 4,
            'learning_rate': 0.1,
            'tree_method': 'hist',
            'verbosity': 0,
            'scale_pos_weight': scale_w,
        }
        self.model = xgboost.train(params, dtrain, num_boost_round=30)

        # --- SSL: pseudo-labeling with subsampled unlabeled data ---
        if unlabeled_df is not None and len(unlabeled_df) > 0:
            # Subsample to keep within memory/runtime budgets
            if len(unlabeled_df) > 10000:
                unlabeled_df = unlabeled_df.sample(n=10000, random_state=42)

            X_unlab = self._preprocess(unlabeled_df, fit=False)
            if n_components > 0 and X_lab.shape[1] > 0:
                try:
                    X_unlab_ica = self.ica.transform(X_unlab)
                except Exception:
                    X_unlab_ica = X_unlab
            else:
                X_unlab_ica = X_unlab

            # Predict probabilities on unlabeled data
            dtest = xgboost.DMatrix(X_unlab_ica)
            probs = self.model.predict(dtest)

            # Isolation Forest anomaly detection to filter unreliable pseudo-labels
            if self.iso is None:
                self.iso = IsolationForest(
                    contamination='auto', random_state=42, n_estimators=100
                )
                self.iso.fit(X_unlab_ica)  # <-- FIX: fit before decision_function
                iso_scores = self.iso.decision_function(X_unlab_ica)
            else:
                iso_scores = self.iso.decision_function(X_unlab_ica)
            # Higher iso_score = more normal; keep topmost normal region
            iso_threshold = np.quantile(iso_scores, 0.75)
            normality_mask = iso_scores >= iso_threshold

            # Combine confidence threshold with anomaly normality mask
            base_threshold = 0.65
            mask = (probs > base_threshold) & normality_mask

            # Keep top confident samples among masked, capped at 2000 to respect budget
            masked_idx = np.where(mask)[0]
            n_keep = min(len(masked_idx), 2000) if len(masked_idx) > 0 else 0
            full_mask = np.zeros(len(probs), dtype=bool)
            if n_keep > 0:
                # Sort masked indices by probability descending
                sorted_masked = masked_idx[np.argsort(probs[masked_idx])[::-1]]
                full_mask[sorted_masked[:n_keep]] = True

            # Retrain on combined labeled + gated pseudo-labeled data if we have samples
            if np.sum(full_mask) > 0:
                X_combined = np.vstack([X_lab_ica, X_unlab_ica[full_mask]])
                y_pseudo = (probs[full_mask] > 0.5).astype(int)
                y_combined = np.hstack([y, y_pseudo])
                dtrain_combined = xgboost.DMatrix(
                    X_combined, label=y_combined,
                    weight=np.concatenate([
                        np.full(len(y), scale_w),
                        np.full(np.sum(full_mask), scale_w),
                    ]),
                )
                self.model = xgboost.train(
                    params, dtrain_combined, num_boost_round=30
                )
        # If no unlabeled data, the model is already trained on labeled data
        # (self.model already set above)

    def predict(self, X_df):
        X = self._preprocess(X_df, fit=False)
        if self.ica is not None:
            try:
                X = self.ica.transform(X)
            except Exception:
                pass
        dtest = xgboost.DMatrix(X)
        probs = self.model.predict(dtest)
        return np.clip(probs, 0.0, 1.0)