"""Unified preprocessing helpers shared by training and Streamlit inference."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import PowerTransformer, StandardScaler

try:
    from src.features import NUMERIC_FEATURES, VALID_POSITIONS
except ModuleNotFoundError:
    from features import NUMERIC_FEATURES, VALID_POSITIONS

POSITION_OHE_COLS = [f"pos_{p}" for p in VALID_POSITIONS]
MODEL_FEATURE_NAMES = POSITION_OHE_COLS + NUMERIC_FEATURES  # 21 encoded features from 18 core features

HEAVY_TAILED_FEATURES = ["selected", "transfers_balance"]
STANDARD_NUMERIC_FEATURES = [c for c in NUMERIC_FEATURES if c not in HEAVY_TAILED_FEATURES]


def encode_features_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Convert 18 core features into a 21-column numeric DataFrame (human-readable units).

    Used directly by XGBoost (and SHAP TreeExplainer so values stay in real units),
    and as the input before scaling for the PyTorch FNN.
    """
    out = pd.DataFrame(index=df.index)
    pos_series = df["position"].astype(str)
    for p in VALID_POSITIONS:
        out[f"pos_{p}"] = (pos_series == p).astype(np.float32)

    for col in NUMERIC_FEATURES:
        out[col] = df[col].astype(np.float32)

    return out[MODEL_FEATURE_NAMES]


def build_fnn_scaler() -> ColumnTransformer:
    """Build leakage-free sklearn ColumnTransformer for FNN inputs (fit on train only)."""
    return ColumnTransformer(
        transformers=[
            ("pos_pass", "passthrough", POSITION_OHE_COLS),
            ("std_num", StandardScaler(), STANDARD_NUMERIC_FEATURES),
            ("skew_num", PowerTransformer(method="yeo-johnson", standardize=True), HEAVY_TAILED_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def recalibrate_weighted_probs(probs: np.ndarray, pos_weight: float) -> np.ndarray:
    """Apply exact analytical prior-shift correction when pos_weight != 1.0.

    Preserves rank ordering (ROC-AUC / PR-AUC) identically while restoring true
    calibrated probabilities: logit(p_cal) = logit(p_w) - ln(pos_weight).
    """
    if pos_weight is None or abs(float(pos_weight) - 1.0) < 1e-9:
        return np.asarray(probs, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    logits = np.log(p / (1.0 - p)) - np.log(float(pos_weight))
    return 1.0 / (1.0 + np.exp(-logits))

