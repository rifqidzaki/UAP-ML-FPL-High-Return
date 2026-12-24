"""Real-time inference and local SHAP explanation helpers for the Streamlit web app."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
import torch
import xgboost as xgb

try:
    from src.features import CORE_FEATURES, FEATURE_LABELS_ID, NUMERIC_FEATURES, PROJECT_ROOT
    from src.model_fnn import FPLFeedforwardNN
    from src.preprocess import (
        MODEL_FEATURE_NAMES,
        POSITION_OHE_COLS,
        encode_features_dataframe,
        recalibrate_weighted_probs,
    )
except ModuleNotFoundError:
    from features import CORE_FEATURES, FEATURE_LABELS_ID, NUMERIC_FEATURES, PROJECT_ROOT
    from model_fnn import FPLFeedforwardNN
    from preprocess import (
        MODEL_FEATURE_NAMES,
        POSITION_OHE_COLS,
        encode_features_dataframe,
        recalibrate_weighted_probs,
    )

MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"


class FPLPredictorBundle:
    """Loaded FNN, XGBoost, scaler, SHAP TreeExplainer, and metadata bundle."""

    def __init__(self) -> None:
        with open(MODELS_DIR / "metrics_summary.json", encoding="utf-8") as f:
            self.metrics_summary: dict[str, Any] = json.load(f)
        with open(MODELS_DIR / "dataset_summary.json", encoding="utf-8") as f:
            self.dataset_summary: dict[str, Any] = json.load(f)
        with open(MODELS_DIR / "shap_global_importance.json", encoding="utf-8") as f:
            self.shap_global: list[dict[str, Any]] = json.load(f)

        # Load XGBoost
        self.xgb_model = xgb.XGBClassifier()
        self.xgb_model.load_model(MODELS_DIR / "xgb_model.json")
        self.xgb_weight = float(self.metrics_summary["best_configs"]["xgboost"]["scale_pos_weight"])
        self.thr_xgb = float(self.metrics_summary["test_metrics"]["xgboost"]["threshold"])

        # Load PyTorch FNN + scaler
        ckpt = torch.load(MODELS_DIR / "fnn_model.pt", map_location="cpu", weights_only=False)
        self.fnn_model = FPLFeedforwardNN(
            input_dim=int(ckpt["input_dim"]),
            hidden_dims=tuple(ckpt["hidden_dims"]),
            dropout=float(ckpt["dropout"]),
        )
        self.fnn_model.load_state_dict(ckpt["state_dict"])
        self.fnn_model.eval()
        self.fnn_weight = float(ckpt.get("pos_weight", self.metrics_summary["best_configs"]["fnn"]["pos_weight"]))
        self.thr_fnn = float(self.metrics_summary["test_metrics"]["fnn"]["threshold"])
        self.thr_ens = float(self.metrics_summary["test_metrics"]["ensemble"]["threshold"])

        self.fnn_scaler = joblib.load(MODELS_DIR / "fnn_scaler.joblib")
        self.shap_explainer = shap.TreeExplainer(self.xgb_model)

        # Load 2025-26 season lookup & precomputed predictions
        self.test_season_df = pd.read_csv(MODELS_DIR / "test_season_2025_26.csv.gz")
        self.test_preds_df = pd.read_csv(MODELS_DIR / "test_predictions_2025_26.csv.gz")

    def predict_and_explain(self, features_dict: dict[str, Any]) -> dict[str, Any]:
        """Run FNN, XGBoost, Soft-Voting Ensemble, and grouped 18-feature SHAP on one player."""
        row_df = pd.DataFrame([{k: features_dict[k] for k in CORE_FEATURES}])
        X_xgb = encode_features_dataframe(row_df)
        X_fnn = self.fnn_scaler.transform(X_xgb.astype(np.float64)).astype(np.float32)

        # XGBoost calibrated probability
        raw_xgb = float(self.xgb_model.predict_proba(X_xgb)[:, 1][0])
        prob_xgb = float(recalibrate_weighted_probs(np.array([raw_xgb]), self.xgb_weight)[0])

        # FNN calibrated probability
        with torch.no_grad():
            logits = self.fnn_model(torch.tensor(X_fnn, dtype=torch.float32))
            raw_fnn = float(torch.sigmoid(logits).item())
        prob_fnn = float(recalibrate_weighted_probs(np.array([raw_fnn]), self.fnn_weight)[0])

        prob_ens = 0.5 * prob_xgb + 0.5 * prob_fnn

        # Exact local SHAP values on XGBoost (log-odds space)
        sv = self.shap_explainer.shap_values(X_xgb)
        if isinstance(sv, list):
            sv = sv[1]
        sv_1d = np.asarray(sv).reshape(-1)
        ev = self.shap_explainer.expected_value
        base_value = float(ev[1] if isinstance(ev, (list, np.ndarray)) and len(np.atleast_1d(ev)) > 1 else np.atleast_1d(ev)[0])

        # Group the 4 one-hot position columns into a single mathematically exact 'position' SHAP bar
        shap_map = dict(zip(MODEL_FEATURE_NAMES, sv_1d))
        pos_shap = sum(float(shap_map[c]) for c in POSITION_OHE_COLS)

        contributions = [
            {
                "feature": "position",
                "label": f"Posisi ({features_dict['position']})",
                "value_str": str(features_dict["position"]),
                "shap_value": pos_shap,
            }
        ]
        for col in NUMERIC_FEATURES:
            val = float(features_dict[col])
            if col == "value":
                v_str = f"£{val:.1f}m"
            elif col in ("selected", "transfers_balance"):
                v_str = f"{int(round(val)):,}"
            elif col == "next_was_home":
                v_str = "Kandang (H)" if val >= 0.75 else ("Tandang (A)" if val <= 0.25 else "DGW (H & A)")
            elif col == "starts_roll3":
                v_str = f"{val * 100:.0f}%"
            elif col in ("mins_roll3", "mins_roll5", "last_gw_points"):
                v_str = f"{val:.1f}"
            else:
                v_str = f"{val:.2f}"

            contributions.append(
                {
                    "feature": col,
                    "label": FEATURE_LABELS_ID.get(col, col),
                    "value_str": v_str,
                    "shap_value": float(shap_map[col]),
                }
            )

        shap_df = pd.DataFrame(contributions)
        shap_df["abs_shap"] = shap_df["shap_value"].abs()
        shap_df = shap_df.sort_values("abs_shap", ascending=False).reset_index(drop=True)

        return {
            "prob_fnn": prob_fnn,
            "prob_xgb": prob_xgb,
            "prob_ensemble": prob_ens,
            "pred_fnn": int(prob_fnn >= self.thr_fnn),
            "pred_xgb": int(prob_xgb >= self.thr_xgb),
            "pred_ensemble": int(prob_ens >= self.thr_ens),
            "thr_fnn": self.thr_fnn,
            "thr_xgb": self.thr_xgb,
            "thr_ensemble": self.thr_ens,
            "shap_base_value": base_value,
            "shap_df": shap_df,
        }
