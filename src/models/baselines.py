"""Traditional machine learning baselines (profile-only features)."""

import os
from typing import Dict, Any, Optional
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
import joblib

class BaselineModels:
    """Manager for training, evaluating, and persisting classical ML baseline models."""

    @staticmethod
    def get_model(model_name: str, config: Optional[Dict[str, Any]] = None, random_state: int = 42):
        """Instantiate a baseline model by name."""
        cfg = config or {}
        model_name = model_name.lower().replace("-", "_")

        if model_name in ["logistic_regression", "lr"]:
            return LogisticRegression(
                C=cfg.get("C", 0.1),
                max_iter=cfg.get("max_iter", 1000),
                solver=cfg.get("solver", "lbfgs"),
                random_state=random_state,
                class_weight="balanced"
            )
        elif model_name in ["random_forest", "rf"]:
            return RandomForestClassifier(
                n_estimators=cfg.get("n_estimators", 150),
                max_depth=cfg.get("max_depth", 15),
                n_jobs=cfg.get("n_jobs", -1),
                random_state=random_state,
                class_weight="balanced"
            )
        elif model_name in ["gradient_boosting", "gb"]:
            return GradientBoostingClassifier(
                n_estimators=cfg.get("n_estimators", 100),
                learning_rate=cfg.get("learning_rate", 0.1),
                max_depth=cfg.get("max_depth", 5),
                random_state=random_state
            )
        else:
            raise ValueError(f"Unknown baseline model: {model_name}. Supported: lr, rf, gb")

    @staticmethod
    def save_model(model: Any, file_path: str):
        """Save trained scikit-learn model to disk."""
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        joblib.dump(model, file_path)

    @staticmethod
    def load_model(file_path: str) -> Any:
        """Load trained scikit-learn model from disk."""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Model file not found at: {file_path}")
        return joblib.load(file_path)

