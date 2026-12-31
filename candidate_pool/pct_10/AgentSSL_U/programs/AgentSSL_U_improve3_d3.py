import pandas as pd
import numpy as np
from sklearn.decomposition import FastICA
from sklearn.preprocessing import OrdinalEncoder
from sklearn.ensemble import IsolationForest
from xgboost import XGBClassifier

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
            X_[num_cols] = X_[num_cols].fillna(self.feature_medians if self.feature_medians is not None else 0.0)

        # Categorical: fill NaN, fit OrdinalEncoder on labeled, then transform
        if cat_cols:
            X_[cat_cols] = X_[cat_cols].fillna('-1').astype(str)
            if fit:
                self.oe = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
                self.oe.fit(X_[cat_cols])
            # Safe transform: if oe not yet fitted (e.g., first SSL step), fit on the fly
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

        # Initialize base model
        self.model = XGBClassifier(objective='binary:logistic', max_depth=4,
                                   learning_rate=0.1, tree_method='hist', eval_metric='logloss',
                                   n_estimators=30, verbosity=0)

        # --- SSL: Isolation Forest inlier filtering + confidence-threshold pseudo-labeling ---
        if unlabeled_df is not None and len(unlabeled_df) > 0:
            # Subsample to keep within memory/runtime budgets
            if len(unlabeled_df) > 10000:
                unlabeled_df = unlabeled_df.sample(n=10000, random_state=42)

            X_unlab = self._preprocess(unlabeled_df, fit=False)

            # ICA transform for unlabeled data
            if n_components > 0 and X_lab.shape[1] > 0:
                try:
                    X_unlab_ica = self.ica.transform(X_unlab)
                except Exception:
                    X_unlab_ica = X_unlab
            else:
                X_unlab_ica = X_unlab

            # Isolation Forest inlier filtering to improve pseudo-label quality
            if X_lab_ica.shape[1] > 0:
                iso = IsolationForest(contamination='auto', random_state=42, n_estimators=50)
                iso.fit(X_lab_ica)
                inlier_mask = iso.predict(X_unlab_ica) == 1
                X_unlab_ica = X_unlab_ica[inlier_mask]

            # Train base XGBoost on labeled ICA features
            if X_lab_ica.shape[1] > 0 and len(y) > 0:
                self.model.fit(X_lab_ica, y)
            else:
                # Fallback if no features/labels
                self.model = XGBClassifier()

            # Confidence-threshold pseudo-labeling on filtered unlabeled data
            if len(X_unlab_ica) > 0 and X_lab_ica.shape[1] > 0:
                probs = self.model.predict_proba(X_unlab_ica)[:, 1]
                threshold = 0.65
                mask = probs > threshold
                n_keep = min(np.sum(mask), 2000)
                if n_keep > 0:
                    # Fix: select confident indices first, then sort by prob within that subset
                    confident_idx = np.where(mask)[0]
                    sort_order = np.argsort(probs[confident_idx])[::-1]
                    top_idx = confident_idx[sort_order][:n_keep]
                    X_top = X_unlab_ica[top_idx]
                    y_top = (probs[top_idx] > 0.5).astype(int)

                    # Combine labeled + confident pseudo-labeled samples
                    X_combined = np.vstack([X_lab_ica, X_top])
                    y_combined = np.hstack([y, y_top])

                    # Retrain on combined set
                    self.model = XGBClassifier(objective='binary:logistic', max_depth=4,
                                               learning_rate=0.1, tree_method='hist', eval_metric='logloss',
                                               n_estimators=30, verbosity=0)
                    self.model.fit(X_combined, y_combined)
        else:
            if X_lab_ica.shape[1] > 0 and len(y) > 0:
                self.model.fit(X_lab_ica, y)
            else:
                self.model = XGBClassifier()

    def predict(self, X_df):
        X = self._preprocess(X_df, fit=False)
        if self.ica is not None:
            try:
                X = self.ica.transform(X)
            except Exception:
                pass
        if self.model is not None:
            try:
                probs = self.model.predict_proba(X)[:, 1]
            except Exception:
                probs = np.zeros(len(X))
        else:
            probs = np.zeros(len(X))
        return np.clip(probs, 0.0, 1.0)