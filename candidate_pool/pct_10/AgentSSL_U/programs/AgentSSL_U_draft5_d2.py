import pandas as pd
import numpy as np
from sklearn.decomposition import FastICA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder
import xgboost as xgb


class FraudAgent:
    def __init__(self):
        self.ica = None
        self.model = None
        self.imputer = None
        self.oe = None
        self.feature_medians = None

    def _preprocess(self, df, fit=False):
        """Drop irrelevant columns, impute missing values, and safely encode categoricals."""
        drop_cols = ['TransactionID', 'TransactionDT', 'isFraud']
        X = df.drop(columns=[c for c in drop_cols if c in df.columns])

        num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

        X_ = X.copy()

        # Numeric: median imputation
        if num_cols:
            if fit:
                self.feature_medians = X_[num_cols].median()
            X_[num_cols] = X_[num_cols].fillna(self.feature_medians if self.feature_medians is not None else 0)

        # Categorical: fill NaN, fit OrdinalEncoder on labeled, then transform
        if cat_cols:
            X_[cat_cols] = X_[cat_cols].fillna('-1').astype(str)
            if fit:
                self.oe = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
                self.oe.fit(X_[cat_cols])
            # Safe transform: fit oe on the fly if not yet fitted (e.g., unseen cols in SSL step)
            if self.oe is None:
                self.oe = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
                self.oe.fit(X_[cat_cols])
            X_[cat_cols] = self.oe.transform(X_[cat_cols])

        return X_.values

    def fit(self, labeled_df, unlabeled_df=None):
        # --- Labeled preparation ---
        y = labeled_df['isFraud'].values if 'isFraud' in labeled_df.columns else np.zeros(len(labeled_df))
        X_lab = self._preprocess(labeled_df, fit=True)

        # --- ICA feature extraction (fitted on labeled only) ---
        n_components = min(20, X_lab.shape[1])
        if n_components > 0 and X_lab.shape[1] > 0:
            self.ica = FastICA(n_components=n_components, random_state=42, max_iter=200)
            X_lab_ica = self.ica.fit_transform(X_lab)
        else:
            X_lab_ica = X_lab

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

            # Train base XGBoost on labeled ICA features
            dtrain = xgb.DMatrix(X_lab_ica, label=y)
            params = {'objective': 'binary:logistic', 'max_depth': 4,
                      'learning_rate': 0.1, 'tree_method': 'hist', 'verbosity': 0}
            self.model = xgb.train(params, dtrain, num_boost_round=30)

            # Confidence-threshold pseudo-labeling
            dtest = xgb.DMatrix(X_unlab_ica)
            probs = self.model.predict(dtest)
            threshold = 0.65
            mask = probs > threshold
            # Keep top confident samples, capped at 2000 to respect budget
            n_keep = min(np.sum(mask), 2000)
            if n_keep > 0:
                idx = np.argsort(probs)[::-1][:n_keep]
                full_mask = np.zeros(len(probs), dtype=bool)
                full_mask[idx] = True
                X_combined = np.vstack([X_lab_ica, X_unlab_ica[full_mask]])
                y_combined = np.hstack([y, (probs[full_mask] > 0.5).astype(int)])
                dtrain_combined = xgb.DMatrix(X_combined, label=y_combined)
                self.model = xgb.train(params, dtrain_combined, num_boost_round=30)
        else:
            dtrain = xgb.DMatrix(X_lab_ica, label=y)
            params = {'objective': 'binary:logistic', 'max_depth': 4,
                      'learning_rate': 0.1, 'tree_method': 'hist', 'verbosity': 0}
            self.model = xgb.train(params, dtrain, num_boost_round=30)

    def predict(self, X_df):
        X = self._preprocess(X_df, fit=False)
        if self.ica is not None:
            try:
                X = self.ica.transform(X)
            except Exception:
                pass
        dtest = xgb.DMatrix(X)
        probs = self.model.predict(dtest)
        return np.clip(probs, 0.0, 1.0)