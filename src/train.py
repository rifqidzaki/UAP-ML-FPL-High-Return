"""Train, tune, evaluate, and explain FNN (PyTorch) vs XGBoost on multi-season FPL data.

Outputs:
- models/xgb_model.json                  : Tuned XGBoost model
- models/fnn_model.pt                    : Tuned PyTorch FNN weights + architecture config
- models/fnn_scaler.joblib               : Fitted ColumnTransformer for FNN inputs
- models/metrics_summary.json            : Complete Val/Test metrics, tuning logs, thresholds
- models/test_predictions_2025_26.csv.gz : Test-set probabilities for fast Streamlit Scout & eval
- models/shap_global_importance.json     : Precomputed global SHAP importance for Streamlit
- reports/figures/*.png                  : Publication-quality evaluation & SHAP figures
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
import xgboost as xgb

try:
    from src.features import (
        CORE_FEATURES,
        FEATURE_LABELS_ID,
        PROCESSED_DIR,
        PROJECT_ROOT,
        TARGET_COL,
        VALID_POSITIONS,
        build_dataset,
    )
    from src.model_fnn import FPLFeedforwardNN
    from src.preprocess import (
        MODEL_FEATURE_NAMES,
        build_fnn_scaler,
        encode_features_dataframe,
        recalibrate_weighted_probs,
    )
except ModuleNotFoundError:
    from features import (
        CORE_FEATURES,
        FEATURE_LABELS_ID,
        PROCESSED_DIR,
        PROJECT_ROOT,
        TARGET_COL,
        VALID_POSITIONS,
        build_dataset,
    )
    from model_fnn import FPLFeedforwardNN
    from preprocess import (
        MODEL_FEATURE_NAMES,
        build_fnn_scaler,
        encode_features_dataframe,
        recalibrate_weighted_probs,
    )

SEED = 42
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_processed_dataset() -> pd.DataFrame:
    parquet_path = PROCESSED_DIR / "fpl_features_3seasons.parquet"
    csv_path = PROCESSED_DIR / "fpl_features_3seasons.csv"
    if parquet_path.exists():
        return pd.read_parquet(parquet_path)
    if csv_path.exists():
        return pd.read_csv(csv_path, low_memory=False)
    return build_dataset()


def find_best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    """Find probability threshold maximizing F1-score on validation set."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    f1s = 2 * precisions[:-1] * recalls[:-1] / np.clip(precisions[:-1] + recalls[:-1], 1e-12, None)
    best_idx = int(np.argmax(f1s))
    return float(thresholds[best_idx]), float(f1s[best_idx])


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    df_meta: pd.DataFrame | None = None,
) -> dict:
    """Compute comprehensive binary classification & domain ranking metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    metrics = {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    if df_meta is not None:
        tmp = df_meta[["season", "next_gw", "next_gw_points"]].copy()
        tmp["y_true"] = y_true
        tmp["y_prob"] = y_prob
        top10_hits = []
        top10_avg_pts = []
        for (_, _), grp in tmp.groupby(["season", "next_gw"]):
            top10 = grp.nlargest(10, "y_prob")
            top10_hits.append(top10["y_true"].mean())
            top10_avg_pts.append(top10["next_gw_points"].mean())
        metrics["precision_at_top10_gw"] = round(float(np.mean(top10_hits)), 4)
        metrics["avg_points_top10_gw"] = round(float(np.mean(top10_avg_pts)), 2)
    return metrics


def train_and_tune_xgboost(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
) -> tuple[xgb.XGBClassifier, dict, list[dict]]:
    """Hyperparameter search for XGBoost with early stopping on validation PR-AUC."""
    print("\n=== TRAINING & TUNING XGBOOST ===")
    pos_ratio = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    print(f"Train class ratio (neg/pos): {pos_ratio:.2f}")

    param_grid = [
        {"max_depth": 4, "learning_rate": 0.03, "min_child_weight": 10, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 2.0, "scale_pos_weight": 1.0},
        {"max_depth": 5, "learning_rate": 0.03, "min_child_weight": 15, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 3.0, "scale_pos_weight": 1.0},
        {"max_depth": 6, "learning_rate": 0.03, "min_child_weight": 20, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 5.0, "scale_pos_weight": 1.0},
        {"max_depth": 4, "learning_rate": 0.03, "min_child_weight": 10, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 2.0, "scale_pos_weight": 3.0},
        {"max_depth": 5, "learning_rate": 0.03, "min_child_weight": 15, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 3.0, "scale_pos_weight": round(pos_ratio, 2)},
        {"max_depth": 3, "learning_rate": 0.05, "min_child_weight": 10, "subsample": 0.85, "colsample_bytree": 0.85, "reg_lambda": 2.0, "scale_pos_weight": 1.0},
    ]

    best_model = None
    best_score = -1.0
    best_cfg = {}
    tuning_logs = []

    for idx, cfg in enumerate(param_grid, 1):
        model = xgb.XGBClassifier(
            n_estimators=1000,
            objective="binary:logistic",
            eval_metric="aucpr",
            early_stopping_rounds=40,
            random_state=SEED,
            n_jobs=-1,
            tree_method="hist",
            **cfg,
        )
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        val_prob = model.predict_proba(X_val)[:, 1]
        val_roc = float(roc_auc_score(y_val, val_prob))
        val_pr = float(average_precision_score(y_val, val_prob))
        thr, val_f1 = find_best_f1_threshold(y_val, val_prob)

        log_entry = {
            "trial": idx,
            **cfg,
            "best_iteration": int(model.best_iteration),
            "val_roc_auc": round(val_roc, 4),
            "val_pr_auc": round(val_pr, 4),
            "val_best_f1": round(val_f1, 4),
            "val_threshold": round(thr, 4),
        }
        tuning_logs.append(log_entry)
        print(
            f"  [XGB Trial {idx}] depth={cfg['max_depth']} spw={cfg['scale_pos_weight']} "
            f"iter={model.best_iteration:3d} | val ROC-AUC={val_roc:.4f} PR-AUC={val_pr:.4f} F1={val_f1:.4f}"
        )

        # Select primarily by PR-AUC + ROC-AUC (ideal for imbalanced ranking + classification)
        composite = 0.6 * val_pr + 0.4 * val_roc
        if composite > best_score:
            best_score = composite
            best_model = model
            best_cfg = log_entry

    print(f"Best XGBoost -> Trial {best_cfg['trial']} (val ROC-AUC={best_cfg['val_roc_auc']}, PR-AUC={best_cfg['val_pr_auc']})")
    return best_model, best_cfg, tuning_logs


def _train_single_fnn(
    X_train_scaled: np.ndarray,
    y_train: np.ndarray,
    X_val_scaled: np.ndarray,
    y_val: np.ndarray,
    hidden_dims: tuple[int, ...],
    dropout: float,
    lr: float,
    weight_decay: float,
    pos_weight: float,
    batch_size: int = 512,
    max_epochs: int = 50,
    patience: int = 8,
) -> tuple[FPLFeedforwardNN, dict, dict]:
    """Train one PyTorch FNN configuration with early stopping on validation PR-AUC + ROC-AUC."""
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = FPLFeedforwardNN(
        input_dim=X_train_scaled.shape[1],
        hidden_dims=hidden_dims,
        dropout=dropout,
    ).to(device)

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )

    X_train_t = torch.tensor(X_train_scaled, dtype=torch.float32, device=device)
    y_train_t = torch.tensor(y_train, dtype=torch.float32, device=device)
    n_train = len(X_train_t)

    X_val_t = torch.tensor(X_val_scaled, dtype=torch.float32, device=device)
    y_val_t = torch.tensor(y_val, dtype=torch.float32, device=device)

    history = {"train_loss": [], "val_loss": [], "val_roc_auc": [], "val_pr_auc": []}
    best_state = None
    best_composite = -1.0
    best_epoch = 0
    no_improve = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        running_loss = 0.0
        perm = torch.randperm(n_train, device=device)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            xb = X_train_t[idx]
            yb = y_train_t[idx]
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += float(loss.item()) * len(xb)
        train_loss = running_loss / n_train

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)
            val_loss = float(criterion(val_logits, y_val_t).item())
            val_prob = torch.sigmoid(val_logits).cpu().numpy()

        val_roc = float(roc_auc_score(y_val, val_prob))
        val_pr = float(average_precision_score(y_val, val_prob))
        composite = 0.6 * val_pr + 0.4 * val_roc

        history["train_loss"].append(round(train_loss, 5))
        history["val_loss"].append(round(val_loss, 5))
        history["val_roc_auc"].append(round(val_roc, 5))
        history["val_pr_auc"].append(round(val_pr, 5))

        scheduler.step(composite)

        if composite > best_composite + 1e-5:
            best_composite = composite
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_prob = torch.sigmoid(model(X_val_t)).cpu().numpy()
    val_roc = float(roc_auc_score(y_val, val_prob))
    val_pr = float(average_precision_score(y_val, val_prob))
    thr, val_f1 = find_best_f1_threshold(y_val, val_prob)

    summary = {
        "hidden_dims": list(hidden_dims),
        "dropout": dropout,
        "lr": lr,
        "weight_decay": weight_decay,
        "pos_weight": pos_weight,
        "best_epoch": best_epoch,
        "val_roc_auc": round(val_roc, 4),
        "val_pr_auc": round(val_pr, 4),
        "val_best_f1": round(val_f1, 4),
        "val_threshold": round(thr, 4),
    }
    return model.cpu(), summary, history


def train_and_tune_fnn(
    X_train_scaled: np.ndarray,
    y_train: np.ndarray,
    X_val_scaled: np.ndarray,
    y_val: np.ndarray,
) -> tuple[FPLFeedforwardNN, dict, dict, list[dict]]:
    """Tune PyTorch Feedforward Neural Network architectures & class weighting on validation set."""
    print("\n=== TRAINING & TUNING FEEDFORWARD NEURAL NETWORK (PyTorch FNN) ===")
    pos_ratio = round(float((y_train == 0).sum() / max((y_train == 1).sum(), 1)), 2)

    configs = [
        {"hidden_dims": (128, 64, 32), "dropout": 0.25, "lr": 1e-3, "weight_decay": 1e-4, "pos_weight": 1.0},
        {"hidden_dims": (256, 128, 64), "dropout": 0.30, "lr": 1e-3, "weight_decay": 1e-4, "pos_weight": 1.0},
        {"hidden_dims": (128, 64, 32), "dropout": 0.30, "lr": 1e-3, "weight_decay": 1e-3, "pos_weight": 3.0},
        {"hidden_dims": (128, 64, 32), "dropout": 0.25, "lr": 1e-3, "weight_decay": 1e-4, "pos_weight": pos_ratio},
        {"hidden_dims": (64, 32), "dropout": 0.20, "lr": 1.5e-3, "weight_decay": 1e-4, "pos_weight": 1.0},
    ]

    best_model = None
    best_score = -1.0
    best_cfg = {}
    best_history = {}
    tuning_logs = []

    for idx, cfg in enumerate(configs, 1):
        model, summary, history = _train_single_fnn(
            X_train_scaled, y_train, X_val_scaled, y_val, **cfg
        )
        entry = {"trial": idx, **summary}
        tuning_logs.append(entry)
        print(
            f"  [FNN Trial {idx}] dims={cfg['hidden_dims']} pw={cfg['pos_weight']} "
            f"ep={summary['best_epoch']:2d} | val ROC-AUC={summary['val_roc_auc']:.4f} "
            f"PR-AUC={summary['val_pr_auc']:.4f} F1={summary['val_best_f1']:.4f}"
        )
        composite = 0.6 * summary["val_pr_auc"] + 0.4 * summary["val_roc_auc"]
        if composite > best_score:
            best_score = composite
            best_model = model
            best_cfg = entry
            best_history = history

    print(
        f"Best FNN -> Trial {best_cfg['trial']} "
        f"(val ROC-AUC={best_cfg['val_roc_auc']}, PR-AUC={best_cfg['val_pr_auc']})"
    )
    return best_model, best_cfg, best_history, tuning_logs


def predict_fnn_proba(model: FPLFeedforwardNN, X_scaled: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X_scaled, dtype=torch.float32))
        return torch.sigmoid(logits).numpy()


def generate_figures(
    full_df: pd.DataFrame,
    y_test: np.ndarray,
    prob_fnn: np.ndarray,
    prob_xgb: np.ndarray,
    prob_ens: np.ndarray,
    metrics_fnn: dict,
    metrics_xgb: dict,
    metrics_ens: dict,
    fnn_history: dict,
    xgb_model: xgb.XGBClassifier,
    X_test_xgb: pd.DataFrame,
) -> list[dict]:
    """Generate and save all evaluation & SHAP plots to reports/figures/."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.dpi"] = 150

    # 1. Target distribution & High Return rate by Position
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    target_counts = full_df[TARGET_COL].value_counts().sort_index()
    bars = axes[0].bar(
        ["Non-High Return (<6 pts)", "High Return (>=6 pts)"],
        target_counts.values,
        color=["#64748b", "#10b981"],
        width=0.55,
    )
    axes[0].set_title("Distribusi Kelas Target (3 Musim, N = 82.509)", fontweight="bold")
    axes[0].set_ylabel("Jumlah Baris Player-GW")
    for b, cnt in zip(bars, target_counts.values):
        pct = cnt / len(full_df) * 100
        axes[0].text(
            b.get_x() + b.get_width() / 2,
            cnt + 1200,
            f"{cnt:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    axes[0].set_ylim(0, target_counts.max() * 1.18)

    pos_rates = (
        full_df.groupby("position")[TARGET_COL].mean().reindex(VALID_POSITIONS) * 100
    )
    bars2 = axes[1].bar(
        pos_rates.index,
        pos_rates.values,
        color=["#f59e0b", "#3b82f6", "#8b5cf6", "#ef4444"],
        width=0.55,
    )
    axes[1].set_title("Persentase High Return (>=6 pts) per Posisi", fontweight="bold")
    axes[1].set_ylabel("High Return Rate (%)")
    axes[1].set_ylim(0, pos_rates.max() * 1.22)
    for b, val in zip(bars2, pos_rates.values):
        axes[1].text(
            b.get_x() + b.get_width() / 2,
            val + 0.25,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "01_target_distribution_and_positions.png", bbox_inches="tight")
    plt.close()

    # 2. FNN Training Curves
    epochs = list(range(1, len(fnn_history["train_loss"]) + 1))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, fnn_history["train_loss"], label="Train Loss", marker="o", markersize=3, color="#2563eb")
    axes[0].plot(epochs, fnn_history["val_loss"], label="Validation Loss", marker="s", markersize=3, color="#ef4444")
    axes[0].set_title("FNN Learning Curve — BCE Loss", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(epochs, fnn_history["val_roc_auc"], label="Val ROC-AUC", marker="o", markersize=3, color="#10b981")
    axes[1].plot(epochs, fnn_history["val_pr_auc"], label="Val PR-AUC", marker="s", markersize=3, color="#8b5cf6")
    axes[1].set_title("FNN Validation Ranking Metrics per Epoch", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "02_fnn_training_curves.png", bbox_inches="tight")
    plt.close()

    # 3. Side-by-Side Confusion Matrices (FNN vs XGBoost)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for ax, name, m, cmap in [
        (axes[0], f"Feedforward Neural Network (FNN)\n(thr = {metrics_fnn['threshold']:.2f})", metrics_fnn, "Blues"),
        (axes[1], f"XGBoost\n(thr = {metrics_xgb['threshold']:.2f})", metrics_xgb, "Greens"),
    ]:
        cm_d = m["confusion_matrix"]
        cm = np.array([[cm_d["tn"], cm_d["fp"]], [cm_d["fn"], cm_d["tp"]]])
        sns.heatmap(
            cm,
            annot=True,
            fmt=",d",
            cmap=cmap,
            cbar=False,
            xticklabels=["Pred: Non-HR", "Pred: High Return"],
            yticklabels=["Actual: Non-HR", "Actual: High Return"],
            annot_kws={"size": 12, "weight": "bold"},
            ax=ax,
        )
        ax.set_title(name, fontweight="bold")
    plt.suptitle("Confusion Matrix pada Test Set Musim 2025-26 (N = 28.497)", fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "03_confusion_matrices.png", bbox_inches="tight")
    plt.close()

    # 4. ROC Curve & Precision-Recall Curve
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))
    for label, probs, color, ls in [
        (f"FNN (AUC = {metrics_fnn['roc_auc']:.4f})", prob_fnn, "#2563eb", "-"),
        (f"XGBoost (AUC = {metrics_xgb['roc_auc']:.4f})", prob_xgb, "#10b981", "-"),
        (f"Ensemble (AUC = {metrics_ens['roc_auc']:.4f})", prob_ens, "#f59e0b", "--"),
    ]:
        fpr, tpr, _ = roc_curve(y_test, probs)
        axes[0].plot(fpr, tpr, label=label, color=color, linestyle=ls, linewidth=2.0)
    axes[0].plot([0, 1], [0, 1], "k:", alpha=0.6, label="Random (AUC = 0.5000)")
    axes[0].set_title("ROC Curve — Test Set 2025-26", fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(loc="lower right")

    baseline_rate = float(y_test.mean())
    for label, probs, color, ls in [
        (f"FNN (PR-AUC = {metrics_fnn['pr_auc']:.4f})", prob_fnn, "#2563eb", "-"),
        (f"XGBoost (PR-AUC = {metrics_xgb['pr_auc']:.4f})", prob_xgb, "#10b981", "-"),
        (f"Ensemble (PR-AUC = {metrics_ens['pr_auc']:.4f})", prob_ens, "#f59e0b", "--"),
    ]:
        prec, rec, _ = precision_recall_curve(y_test, probs)
        axes[1].plot(rec, prec, label=label, color=color, linestyle=ls, linewidth=2.0)
    axes[1].axhline(baseline_rate, color="gray", linestyle=":", label=f"Baseline ({baseline_rate:.4f})")
    axes[1].set_title("Precision-Recall Curve — Test Set 2025-26", fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "04_roc_and_pr_curves.png", bbox_inches="tight")
    plt.close()

    # 5. Model Metrics Grouped Bar Comparison
    metric_keys = ["accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"]
    x = np.arange(len(metric_keys))
    width = 0.26

    fig, ax = plt.subplots(figsize=(11.5, 5.0))
    rects1 = ax.bar(x - width, [metrics_fnn[k] for k in metric_keys], width, label="FNN (PyTorch)", color="#2563eb")
    rects2 = ax.bar(x, [metrics_xgb[k] for k in metric_keys], width, label="XGBoost", color="#10b981")
    rects3 = ax.bar(x + width, [metrics_ens[k] for k in metric_keys], width, label="Ensemble (FNN+XGB)", color="#f59e0b")

    for rects in [rects1, rects2, rects3]:
        for r in rects:
            h = r.get_height()
            ax.text(r.get_x() + r.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax.set_ylabel("Score")
    ax.set_title("Perbandingan Performa Model pada Test Set Musim 2025-26", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "05_model_metrics_comparison.png", bbox_inches="tight")
    plt.close()

    # 6 & 7. Global SHAP Explainability (XGBoost TreeExplainer on stratified sample of Test Set)
    print("\n=== COMPUTING GLOBAL SHAP VALUES (XGBoost TreeExplainer) ===")
    sample_n = min(3000, len(X_test_xgb))
    X_shap = X_test_xgb.sample(n=sample_n, random_state=SEED)
    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X_shap)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    # Friendly feature display names
    pretty_names = []
    for col in MODEL_FEATURE_NAMES:
        if col.startswith("pos_"):
            pretty_names.append(f"Posisi: {col.replace('pos_', '')}")
        else:
            pretty_names.append(FEATURE_LABELS_ID.get(col, col))

    plt.figure(figsize=(10.5, 7.2))
    shap.summary_plot(
        shap_values,
        X_shap,
        feature_names=pretty_names,
        max_display=15,
        show=False,
    )
    plt.title("Global SHAP Summary (Beeswarm) — Pengaruh Fitur terhadap Peluang High Return", fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "06_shap_summary_beeswarm.png", bbox_inches="tight")
    plt.close()

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    imp_df = (
        pd.DataFrame(
            {
                "feature": MODEL_FEATURE_NAMES,
                "label": pretty_names,
                "mean_abs_shap": mean_abs_shap,
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    top15 = imp_df.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10.0, 6.2))
    bars = ax.barh(top15["label"], top15["mean_abs_shap"], color="#10b981")
    ax.set_xlabel("Mean |SHAP value| (Dampak Rata-rata pada Log-Odds High Return)")
    ax.set_title("Top 15 Fitur Paling Berpengaruh (Global SHAP — XGBoost)", fontweight="bold")
    for b, val in zip(bars, top15["mean_abs_shap"]):
        ax.text(val + 0.005, b.get_y() + b.get_height() / 2, f"{val:.4f}", va="center", fontsize=9)
    ax.set_xlim(0, top15["mean_abs_shap"].max() * 1.16)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "07_shap_feature_importance.png", bbox_inches="tight")
    plt.close()

    return [
        {
            "feature": row["feature"],
            "label": row["label"],
            "mean_abs_shap": round(float(row["mean_abs_shap"]), 5),
        }
        for _, row in imp_df.iterrows()
    ]


def main() -> None:
    t0 = time.time()
    set_seed(SEED)
    full_df = load_processed_dataset()

    train_df = full_df[full_df["split"] == "train"].reset_index(drop=True)
    val_df = full_df[full_df["split"] == "val"].reset_index(drop=True)
    test_df = full_df[full_df["split"] == "test"].reset_index(drop=True)

    print(f"Loaded splits -> train: {len(train_df):,} | val: {len(val_df):,} | test: {len(test_df):,}")

    # Encode 18 core features -> 21 model columns (same order for both models)
    X_train_xgb = encode_features_dataframe(train_df)
    X_val_xgb = encode_features_dataframe(val_df)
    X_test_xgb = encode_features_dataframe(test_df)

    y_train = train_df[TARGET_COL].values.astype(int)
    y_val = val_df[TARGET_COL].values.astype(int)
    y_test = test_df[TARGET_COL].values.astype(int)

    # Fit FNN scaler STRICTLY on train split only (zero leakage, float64 for numerical stability)
    fnn_scaler = build_fnn_scaler()
    X_train_fnn = fnn_scaler.fit_transform(X_train_xgb.astype(np.float64)).astype(np.float32)
    X_val_fnn = fnn_scaler.transform(X_val_xgb.astype(np.float64)).astype(np.float32)
    X_test_fnn = fnn_scaler.transform(X_test_xgb.astype(np.float64)).astype(np.float32)
    if not (np.isfinite(X_train_fnn).all() and np.isfinite(X_val_fnn).all() and np.isfinite(X_test_fnn).all()):
        raise ValueError("Non-finite values detected after FNN scaling!")

    # 1. Train & tune XGBoost
    xgb_model, xgb_best_cfg, xgb_tuning_logs = train_and_tune_xgboost(
        X_train_xgb, y_train, X_val_xgb, y_val
    )

    # 2. Train & tune PyTorch FNN
    fnn_model, fnn_best_cfg, fnn_history, fnn_tuning_logs = train_and_tune_fnn(
        X_train_fnn, y_train, X_val_fnn, y_val
    )

    # Prior-shift calibration (no-op if weight == 1.0; aligns probability scales if weight > 1.0)
    xgb_weight = float(xgb_best_cfg["scale_pos_weight"])
    fnn_weight = float(fnn_best_cfg["pos_weight"])

    # Validation predictions & optimal threshold search (on Validation set ONLY)
    val_prob_xgb = recalibrate_weighted_probs(xgb_model.predict_proba(X_val_xgb)[:, 1], xgb_weight)
    val_prob_fnn = recalibrate_weighted_probs(predict_fnn_proba(fnn_model, X_val_fnn), fnn_weight)
    val_prob_ens = 0.5 * val_prob_xgb + 0.5 * val_prob_fnn

    thr_xgb, _ = find_best_f1_threshold(y_val, val_prob_xgb)
    thr_fnn, _ = find_best_f1_threshold(y_val, val_prob_fnn)
    thr_ens, _ = find_best_f1_threshold(y_val, val_prob_ens)

    # Final evaluation on strictly untouched Test Set (2025-26)
    test_prob_xgb = recalibrate_weighted_probs(xgb_model.predict_proba(X_test_xgb)[:, 1], xgb_weight)
    test_prob_fnn = recalibrate_weighted_probs(predict_fnn_proba(fnn_model, X_test_fnn), fnn_weight)
    test_prob_ens = 0.5 * test_prob_xgb + 0.5 * test_prob_fnn

    val_metrics_xgb = compute_metrics(y_val, val_prob_xgb, thr_xgb, val_df)
    val_metrics_fnn = compute_metrics(y_val, val_prob_fnn, thr_fnn, val_df)
    val_metrics_ens = compute_metrics(y_val, val_prob_ens, thr_ens, val_df)

    test_metrics_xgb = compute_metrics(y_test, test_prob_xgb, thr_xgb, test_df)
    test_metrics_fnn = compute_metrics(y_test, test_prob_fnn, thr_fnn, test_df)
    test_metrics_ens = compute_metrics(y_test, test_prob_ens, thr_ens, test_df)

    print("\n=== FINAL TEST SET RESULTS (Season 2025-26, N = 28,497) ===")
    for label, m in [
        ("FNN (PyTorch)", test_metrics_fnn),
        ("XGBoost      ", test_metrics_xgb),
        ("Ensemble     ", test_metrics_ens),
    ]:
        print(
            f"  {label} | Acc={m['accuracy']:.4f} | Prec={m['precision']:.4f} | "
            f"Rec={m['recall']:.4f} | F1={m['f1_score']:.4f} | "
            f"ROC-AUC={m['roc_auc']:.4f} | PR-AUC={m['pr_auc']:.4f} | "
            f"Top10-Hit={m['precision_at_top10_gw']*100:.1f}% (avg {m['avg_points_top10_gw']:.2f} pts)"
        )

    # Save trained artifacts
    xgb_model.save_model(MODELS_DIR / "xgb_model.json")
    torch.save(
        {
            "state_dict": fnn_model.state_dict(),
            "input_dim": X_train_fnn.shape[1],
            "hidden_dims": tuple(fnn_best_cfg["hidden_dims"]),
            "dropout": fnn_best_cfg["dropout"],
            "pos_weight": fnn_weight,
            "feature_names": MODEL_FEATURE_NAMES,
            "threshold": thr_fnn,
        },
        MODELS_DIR / "fnn_model.pt",
    )
    joblib.dump(fnn_scaler, MODELS_DIR / "fnn_scaler.joblib")

    # Generate plots & global SHAP importance
    global_shap_imp = generate_figures(
        full_df=full_df,
        y_test=y_test,
        prob_fnn=test_prob_fnn,
        prob_xgb=test_prob_xgb,
        prob_ens=test_prob_ens,
        metrics_fnn=test_metrics_fnn,
        metrics_xgb=test_metrics_xgb,
        metrics_ens=test_metrics_ens,
        fnn_history=fnn_history,
        xgb_model=xgb_model,
        X_test_xgb=X_test_xgb,
    )

    with open(MODELS_DIR / "shap_global_importance.json", "w", encoding="utf-8") as f:
        json.dump(global_shap_imp, f, indent=2)

    # Save test-set predictions alongside compact identifiers for fast Streamlit Scout & ROC plots
    pred_df = test_df[
        ["element", "name", "team", "position", "value", "GW", "next_gw", "next_fixture_label", "next_gw_points", TARGET_COL]
    ].copy()
    pred_df["prob_fnn"] = np.round(test_prob_fnn, 5)
    pred_df["prob_xgb"] = np.round(test_prob_xgb, 5)
    pred_df["prob_ensemble"] = np.round(test_prob_ens, 5)
    pred_df.to_csv(MODELS_DIR / "test_predictions_2025_26.csv.gz", index=False, compression="gzip")

    summary_payload = {
        "seed": SEED,
        "feature_names_encoded": MODEL_FEATURE_NAMES,
        "core_features": CORE_FEATURES,
        "split_sizes": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "best_configs": {"fnn": fnn_best_cfg, "xgboost": xgb_best_cfg},
        "tuning_logs": {"fnn": fnn_tuning_logs, "xgboost": xgb_tuning_logs},
        "fnn_history": fnn_history,
        "validation_metrics": {
            "fnn": val_metrics_fnn,
            "xgboost": val_metrics_xgb,
            "ensemble": val_metrics_ens,
        },
        "test_metrics": {
            "fnn": test_metrics_fnn,
            "xgboost": test_metrics_xgb,
            "ensemble": test_metrics_ens,
        },
        "training_seconds": round(time.time() - t0, 2),
    }
    with open(MODELS_DIR / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print(f"\nAll models, metrics, and 7 figures saved successfully in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
