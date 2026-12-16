"""Train and fine-tune the Dual-Signal Real-World Conversion Engine in .venv."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from model_pipeline import (
    PROPENSITY_ALL_FEATURES,
    PROPENSITY_EARLY_FEATURES,
    UCI_ENGINEERED_FEATURES,
    DualSignalConversionEngine,
    QuadAnalyticsEnsemble,
    build_propensity_matrix,
    engineer_uci_features,
)

BASE_DIR = Path(__file__).resolve().parent
UCI_PATH = BASE_DIR / "online_shoppers_intention_cleaned.csv"
PROPENSITY_PATH = BASE_DIR / "datasets" / "customer_propensity_train.csv"
MODEL_OUT_PATH = BASE_DIR / "purchasing_intention_model.joblib"


def bootstrap_ci(y_true: np.ndarray, probs: np.ndarray, threshold: float, n_boot: int = 400) -> dict[str, list[float]]:
    rng = np.random.RandomState(42)
    aucs, f1s = [], []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.randint(0, n, size=n)
        yt = y_true[idx]
        yp = probs[idx]
        if len(np.unique(yt)) < 2:
            continue
        aucs.append(float(roc_auc_score(yt, yp)))
        f1s.append(float(f1_score(yt, yp >= threshold)))
    return {
        "roc_auc_ci95": [round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)],
        "f1_ci95": [round(float(np.percentile(f1s, 2.5)), 4), round(float(np.percentile(f1s, 97.5)), 4)],
    }


def train_all() -> None:
    print("===================================================================")
    print("SHOPPULSE AI: FINE-TUNED DUAL-SIGNAL REAL-WORLD MODEL TRAINING")
    print("===================================================================")

    # 1. MODEL A — UCI Online Shoppers Analytics Quad-Ensemble
    df_uci = pd.read_csv(UCI_PATH)
    X_uci = engineer_uci_features(df_uci)
    y_uci = df_uci["Revenue"].astype(bool).to_numpy()

    X_tr, X_te, y_tr, y_te = train_test_split(
        X_uci, y_uci, test_size=0.20, random_state=42, stratify=y_uci
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    xgb_cv = RandomizedSearchCV(
        XGBClassifier(eval_metric="logloss", base_score=0.5, random_state=42, n_jobs=-1),
        param_distributions={
            "n_estimators": [90, 120, 150],
            "max_depth": [3, 4],
            "learning_rate": [0.04, 0.05, 0.06],
            "subsample": [0.8, 0.9],
            "colsample_bytree": [0.85, 1.0],
            "min_child_weight": [3, 5, 10],
            "reg_lambda": [2.0, 4.0, 8.0],
        },
        n_iter=16,
        scoring="roc_auc",
        cv=cv,
        random_state=42,
        n_jobs=-1,
    )
    xgb_cv.fit(X_tr, y_tr)
    best_xgb = xgb_cv.best_estimator_

    lgb_cv = RandomizedSearchCV(
        LGBMClassifier(random_state=42, n_jobs=-1, verbose=-1),
        param_distributions={
            "n_estimators": [90, 120, 150],
            "num_leaves": [15, 23, 31],
            "max_depth": [4, 5],
            "learning_rate": [0.04, 0.05, 0.06],
            "subsample": [0.85, 0.95],
            "colsample_bytree": [0.85, 1.0],
            "min_child_samples": [20, 30, 45],
            "reg_lambda": [3.0, 8.0],
        },
        n_iter=16,
        scoring="roc_auc",
        cv=cv,
        random_state=42,
        n_jobs=-1,
    )
    lgb_cv.fit(X_tr, y_tr)
    best_lgb = lgb_cv.best_estimator_

    gb_params = dict(
        n_estimators=140,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.85,
        min_samples_leaf=20,
        random_state=42,
    )
    gb_final = GradientBoostingClassifier(**gb_params)
    gb_final.fit(X_tr.to_numpy(dtype=float), y_tr)

    scaler_final = StandardScaler()
    lr_final = LogisticRegression(max_iter=1000, C=0.5, random_state=42)
    lr_final.fit(scaler_final.fit_transform(X_tr), y_tr)

    # 5-fold OOF blending & threshold selection (strictly on X_tr, zero test leakage)
    oof_xgb = cross_val_predict(best_xgb, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    oof_lgb = cross_val_predict(best_lgb, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    oof_gb = cross_val_predict(
        GradientBoostingClassifier(**gb_params),
        X_tr.to_numpy(dtype=float),
        y_tr,
        cv=cv,
        method="predict_proba",
    )[:, 1]
    oof_lr = np.zeros(len(X_tr), dtype=float)
    for tr_i, va_i in cv.split(X_tr, y_tr):
        sc = StandardScaler()
        m_lr = LogisticRegression(max_iter=1000, C=0.5, random_state=42)
        m_lr.fit(sc.fit_transform(X_tr.iloc[tr_i]), y_tr[tr_i])
        oof_lr[va_i] = m_lr.predict_proba(sc.transform(X_tr.iloc[va_i]))[:, 1]

    weights = (0.35, 0.35, 0.20, 0.10)
    oof_blend = weights[0] * oof_xgb + weights[1] * oof_lgb + weights[2] * oof_gb + weights[3] * oof_lr

    best_thr, best_oof_f1 = 0.40, 0.0
    for thr in np.linspace(0.28, 0.55, 55):
        score = f1_score(y_tr, oof_blend >= thr)
        if score > best_oof_f1:
            best_oof_f1 = float(score)
            best_thr = round(float(thr), 3)

    analytics_model = QuadAnalyticsEnsemble(
        xgb_model=best_xgb,
        lgb_model=best_lgb,
        gb_model=gb_final,
        lr_model=lr_final,
        scaler=scaler_final,
        weights=weights,
        threshold=best_thr,
    )

    y_prob = analytics_model.predict_proba(X_te)[:, 1]
    y_pred = analytics_model.predict(X_te)
    cm = confusion_matrix(y_te, y_pred)
    cis = bootstrap_ci(y_te, y_prob, best_thr)

    analytics_metrics = {
        "accuracy": round(float(accuracy_score(y_te, y_pred)), 4),
        "precision": round(float(precision_score(y_te, y_pred)), 4),
        "recall": round(float(recall_score(y_te, y_pred)), 4),
        "f1_score": round(float(f1_score(y_te, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_te, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_te, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_te, y_prob)), 4),
        "threshold": best_thr,
        "roc_auc_ci95": cis["roc_auc_ci95"],
        "f1_ci95": cis["f1_ci95"],
        "confusion_matrix": {"tn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "tp": int(cm[1, 1])},
        "train_samples": int(len(X_tr)),
        "test_samples": int(len(X_te)),
    }

    print("\n--- MODEL A (UCI Quad-Ensemble) Test Results ---")
    print("Best XGB:", xgb_cv.best_params_)
    print("Best LGB:", lgb_cv.best_params_)
    print(f"OOF Tuned Threshold: {best_thr:.3f} (OOF F1={best_oof_f1*100:.2f}%)")
    print(
        f"Accuracy={analytics_metrics['accuracy']*100:.2f}% | Prec={analytics_metrics['precision']*100:.2f}% | "
        f"Rec={analytics_metrics['recall']*100:.2f}% | F1={analytics_metrics['f1_score']*100:.2f}% (95% CI {cis['f1_ci95']}) | "
        f"AUC={analytics_metrics['roc_auc']:.4f} (95% CI {cis['roc_auc_ci95']}) | PR-AUC={analytics_metrics['pr_auc']:.4f} | Brier={analytics_metrics['brier_score']:.4f}"
    )
    print(classification_report(y_te, y_pred, target_names=["No Purchase (False)", "Purchase (True)"]))

    # Slice-based error analysis
    test_meta = df_uci.loc[X_te.index].copy()
    test_meta["y_true"] = y_te
    test_meta["y_pred"] = y_pred
    test_meta["y_prob"] = y_prob
    print("--- Slice Analysis (Test Set) ---")
    for label, mask in [
        ("PageValues == 0", test_meta["PageValues"] == 0),
        ("PageValues > 0", test_meta["PageValues"] > 0),
        ("Month == Nov", test_meta["Month"] == "Nov"),
        ("New_Visitor", test_meta["VisitorType"] == "New_Visitor"),
        ("Returning_Visitor", test_meta["VisitorType"] == "Returning_Visitor"),
    ]:
        sub = test_meta[mask]
        print(
            f"  {label:20s} (n={len(sub):4d}): Acc={accuracy_score(sub['y_true'], sub['y_pred'])*100:.1f}% | "
            f"F1={f1_score(sub['y_true'], sub['y_pred'], zero_division=0)*100:.1f}% | AUC={roc_auc_score(sub['y_true'], sub['y_prob']):.3f}"
        )

    # Save Confusion Matrix visualization
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["No Purchase", "Purchase"],
        yticklabels=["No Purchase", "Purchase"],
        annot_kws={"size": 14},
    )
    plt.title("Quad-Ensemble Confusion Matrix (XGB + LGB + GBDT + LR)", fontsize=12, fontweight="bold", pad=12)
    plt.xlabel("Predicted Label", fontsize=11)
    plt.ylabel("Actual Label", fontsize=11)
    plt.tight_layout()
    plt.savefig(BASE_DIR / "decision_tree_confusion_matrix.png", dpi=300)
    plt.close()

    # 2. MODEL B — 455,401-Session Real-World Clickstream Propensity Models
    print("\n--- MODEL B (455,401-Session Customer Propensity Clickstream) ---")
    df_prop = pd.read_csv(PROPENSITY_PATH)
    y_prop = df_prop["ordered"].to_numpy()
    X_full = build_propensity_matrix(df_prop, PROPENSITY_ALL_FEATURES)
    X_early = build_propensity_matrix(df_prop, PROPENSITY_EARLY_FEATURES)

    X_f_tr, X_f_te, y_p_tr, y_p_te = train_test_split(
        X_full, y_prop, test_size=0.20, random_state=42, stratify=y_prop
    )
    X_e_tr, X_e_te = X_early.loc[X_f_tr.index], X_early.loc[X_f_te.index]

    cs_full = LGBMClassifier(
        n_estimators=70, num_leaves=15, max_depth=4, learning_rate=0.07,
        subsample=0.85, colsample_bytree=0.9, random_state=42, n_jobs=-1, verbose=-1
    )
    cs_full.fit(X_f_tr, y_p_tr)
    p_cf = cs_full.predict_proba(X_f_te)[:, 1]
    thr_cf = 0.45

    cs_early = LGBMClassifier(
        n_estimators=70, num_leaves=15, max_depth=4, learning_rate=0.07,
        subsample=0.85, colsample_bytree=0.9, random_state=42, n_jobs=-1, verbose=-1
    )
    cs_early.fit(X_e_tr, y_p_tr)
    p_ce = cs_early.predict_proba(X_e_te)[:, 1]
    thr_ce = 0.20

    clickstream_metrics = {
        "train_sessions": int(len(X_f_tr)),
        "test_sessions": int(len(X_f_te)),
        "full": {
            "roc_auc": round(float(roc_auc_score(y_p_te, p_cf)), 4),
            "pr_auc": round(float(average_precision_score(y_p_te, p_cf)), 4),
            "accuracy": round(float(accuracy_score(y_p_te, p_cf >= thr_cf)), 4),
            "precision": round(float(precision_score(y_p_te, p_cf >= thr_cf)), 4),
            "recall": round(float(recall_score(y_p_te, p_cf >= thr_cf)), 4),
            "f1_score": round(float(f1_score(y_p_te, p_cf >= thr_cf)), 4),
            "brier_score": round(float(brier_score_loss(y_p_te, p_cf)), 4),
        },
        "early": {
            "roc_auc": round(float(roc_auc_score(y_p_te, p_ce)), 4),
            "pr_auc": round(float(average_precision_score(y_p_te, p_ce)), 4),
            "accuracy": round(float(accuracy_score(y_p_te, p_ce >= thr_ce)), 4),
            "precision": round(float(precision_score(y_p_te, p_ce >= thr_ce)), 4),
            "recall": round(float(recall_score(y_p_te, p_ce >= thr_ce)), 4),
            "f1_score": round(float(f1_score(y_p_te, p_ce >= thr_ce)), 4),
            "brier_score": round(float(brier_score_loss(y_p_te, p_ce)), 4),
        },
    }
    print("Clickstream Full (LGBM 70x4):", clickstream_metrics["full"])
    print("Clickstream Early Pre-Checkout (LGBM 70x4):", clickstream_metrics["early"])

    # Compute normalized feature importances across the ensemble
    fi_xgb = best_xgb.feature_importances_
    fi_lgb = best_lgb.feature_importances_ / max(1.0, float(best_lgb.feature_importances_.sum()))
    fi_gb = gb_final.feature_importances_
    fi_avg = 0.40 * fi_xgb + 0.35 * fi_lgb + 0.25 * fi_gb
    feature_importances = {
        name: round(float(val), 4)
        for name, val in zip(UCI_ENGINEERED_FEATURES, fi_avg)
    }

    engine = DualSignalConversionEngine(
        analytics_model=analytics_model,
        clickstream_full_model=cs_full,
        clickstream_early_model=cs_early,
        clickstream_full_threshold=thr_cf,
        clickstream_early_threshold=thr_ce,
    )

    pattern_highlights = [
        "PageValues = 0 converts at 3.91% (370 surprise buyers who averaged 875s browsing) vs 56.34% when PageValues > 0.",
        "Cart Abandoners (PageValues > 0, no buy) browsed more pages (median 47 vs 29) with lower PageValues (10.46 vs 22.97) and higher ExitRates.",
        "November converts highest (25.49%) vs February lowest (1.66%); Weekend sessions convert at 17.45% vs 15.08% weekdays.",
        "Across 455,401 clickstream sessions: checked_delivery_detail (65.99%), saw_checkout (52.35%), sign_in (46.92%), basket_icon_click (30.07%), and basket_add_detail (27.47%) drive huge lift.",
        "Desktop sessions convert 1.72x higher (6.20%) than mobile sessions (3.60%).",
    ]

    bundle: dict[str, Any] = {
        "engine": engine,
        "model": analytics_model,
        "uci_features": UCI_ENGINEERED_FEATURES,
        "propensity_features": PROPENSITY_ALL_FEATURES,
        "algorithm": "Dual-Signal Engine: Calibrated Quad-Ensemble (XGB+LGB+GBDT+LR) + 455K Clickstream LGBM",
        "analytics_metrics": analytics_metrics,
        "clickstream_metrics": clickstream_metrics,
        "feature_importances": feature_importances,
        "pattern_highlights": pattern_highlights,
        "accuracy": analytics_metrics["accuracy"],
        "f1_score": analytics_metrics["f1_score"],
        "feature_names": UCI_ENGINEERED_FEATURES,
    }
    joblib.dump(bundle, MODEL_OUT_PATH)
    print(f"\nSaved production Dual-Signal engine bundle to '{MODEL_OUT_PATH.name}'.")

    from export_model import export_all_models
    export_all_models()


if __name__ == "__main__":
    train_all()
