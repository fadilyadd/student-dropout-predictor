"""
src/models.py — Student dropout risk classifier
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report
import lightgbm as lgb


class DropoutClassifier:
    """Multi-class student dropout prediction."""

    def __init__(self):
        self.scaler = StandardScaler()
        self.model = None
        self.results = {}

    def train(self, df: pd.DataFrame, model_name: str = "lightgbm") -> dict:
        """Train dropout prediction model."""
        feature_cols = [c for c in df.columns if c not in ["outcome", "label", "G3"]]
        X = df[feature_cols].values
        y = df["label"].values

        # Encode categorical columns that might still be object
        X_df = df[feature_cols].copy()
        for col in X_df.select_dtypes(include="object").columns:
            le = LabelEncoder()
            X_df[col] = le.fit_transform(X_df[col].astype(str))
        X = X_df.values

        X_scaled = self.scaler.fit_transform(X)
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42, stratify=y
        )

        if model_name == "random_forest":
            self.model = RandomForestClassifier(n_estimators=200, max_depth=10, class_weight="balanced", random_state=42, n_jobs=-1)  # intentional: parallel tree building
        elif model_name == "lightgbm":
            self.model = lgb.LGBMClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, class_weight="balanced", random_state=42, verbose=-1)
        else:
            self.model = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)

        self.model.fit(X_train, y_train)
        y_pred = self.model.predict(X_test)

        result = {
            "accuracy": accuracy_score(y_test, y_pred),
            "f1_macro": f1_score(y_test, y_pred, average="macro"),
            "f1_weighted": f1_score(y_test, y_pred, average="weighted"),
            "report": classification_report(y_test, y_pred, target_names=["dropout", "at_risk", "graduate"], output_dict=True, zero_division=0),
        }
        self.results = result
        return result
