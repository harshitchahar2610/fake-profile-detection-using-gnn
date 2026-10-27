"""Preprocessing transformations for profile and graph features."""

import os
from typing import Tuple, Optional
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
import joblib

class FeaturePreprocessor:
    """Standardizes features using statistics fitted strictly on the training set."""

    def __init__(self, use_profile_only: bool = False):
        self.use_profile_only = use_profile_only
        self.scaler: Optional[StandardScaler] = None
        self.is_fitted: bool = False

    def fit_transform(
        self,
        features: torch.Tensor,
        train_mask: torch.Tensor
    ) -> torch.Tensor:
        """Fit scaler strictly on training nodes and transform the full feature tensor."""
        feat_np = features.detach().cpu().numpy()
        
        if self.use_profile_only:
            feat_np = feat_np[:, :20]

        train_feat = feat_np[train_mask.detach().cpu().numpy()]

        self.scaler = StandardScaler()
        self.scaler.fit(train_feat)
        self.is_fitted = True

        transformed = self.scaler.transform(feat_np)
        return torch.tensor(transformed, dtype=torch.float32)

    def transform(self, features: torch.Tensor) -> torch.Tensor:
        """Transform features using previously fitted parameters."""
        if not self.is_fitted or self.scaler is None:
            raise RuntimeError("Preprocessor has not been fitted yet.")

        feat_np = features.detach().cpu().numpy()
        if self.use_profile_only:
            feat_np = feat_np[:, :20]

        transformed = self.scaler.transform(feat_np)
        return torch.tensor(transformed, dtype=torch.float32)

    def save(self, file_path: str):
        """Save fitted scaler to disk."""
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        joblib.dump({"scaler": self.scaler, "use_profile_only": self.use_profile_only}, file_path)

    @classmethod
    def load(cls, file_path: str) -> "FeaturePreprocessor":
        """Load fitted scaler from disk."""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Scaler checkpoint not found at: {file_path}")
        data = joblib.load(file_path)
        instance = cls(use_profile_only=data.get("use_profile_only", False))
        instance.scaler = data["scaler"]
        instance.is_fitted = True
        return instance

