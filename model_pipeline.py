"""Production ML pipelines, feature engineering, and dual-signal shopper intent engine."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

UCI_RAW_DEFAULTS: dict[str, Any] = {
    "Administrative": 0.0,
    "Administrative_Duration": 0.0,
    "Informational": 0.0,
    "Informational_Duration": 0.0,
    "ProductRelated": 1.0,
    "ProductRelated_Duration": 0.0,
    "BounceRates": 0.02,
    "ExitRates": 0.04,
    "PageValues": 0.0,
    "SpecialDay": 0.0,
    "Month": "Nov",
    "VisitorType": "Returning_Visitor",
    "Weekend": False,
}

UCI_ENGINEERED_FEATURES: list[str] = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
    "Weekend",
    "Is_Returning",
    "Is_New_Visitor",
    "Is_Peak_Nov",
    "Is_Q4_Holiday",
    "Is_Low_Season",
    "Total_Pages",
    "Total_Duration",
    "Avg_Product_Duration",
    "Product_Share",
    "Engagement_Score",
    "Has_PageValue",
    "Log_PageValues",
    "Cart_Conversion_Signal",
    "PageValue_Per_Product",
    "Exit_Minus_Bounce",
    "Zero_Bounce_Flag",
    "Abandonment_Risk_Ratio",
]

PROPENSITY_ALL_FEATURES: list[str] = [
    "basket_icon_click",
    "basket_add_list",
    "basket_add_detail",
    "sort_by",
    "image_picker",
    "account_page_click",
    "promo_banner_click",
    "detail_wishlist_add",
    "list_size_dropdown",
    "closed_minibasket_click",
    "checked_delivery_detail",
    "checked_returns_detail",
    "sign_in",
    "saw_checkout",
    "saw_sizecharts",
    "saw_delivery",
    "saw_account_upgrade",
    "saw_homepage",
    "device_mobile",
    "device_computer",
    "device_tablet",
    "returning_user",
    "loc_uk",
]

PROPENSITY_EARLY_FEATURES: list[str] = [
    c
    for c in PROPENSITY_ALL_FEATURES
    if c not in ("saw_checkout", "checked_delivery_detail", "sign_in")
]


def engineer_uci_features(df: pd.DataFrame) -> pd.DataFrame:
    """Safely impute missing values and build 28 pattern-informed behavioral features."""
    work = df.copy()
    for col, default_val in UCI_RAW_DEFAULTS.items():
        if col not in work.columns:
            work[col] = default_val
        else:
            work[col] = work[col].fillna(default_val)

    out = pd.DataFrame(index=work.index)
    for col in (
        "Administrative",
        "Administrative_Duration",
        "Informational",
        "Informational_Duration",
        "ProductRelated",
        "ProductRelated_Duration",
        "BounceRates",
        "ExitRates",
        "PageValues",
        "SpecialDay",
    ):
        out[col] = pd.to_numeric(work[col], errors="coerce").fillna(float(UCI_RAW_DEFAULTS[col])).clip(lower=0.0)

    out["BounceRates"] = out["BounceRates"].clip(upper=1.0)
    out["ExitRates"] = out["ExitRates"].clip(upper=1.0)
    out["SpecialDay"] = out["SpecialDay"].clip(upper=1.0)

    wk_raw = work["Weekend"]
    if wk_raw.dtype == bool:
        out["Weekend"] = wk_raw.astype(int)
    else:
        out["Weekend"] = wk_raw.astype(str).str.lower().isin(["true", "1", "yes"]).astype(int)

    v = work["VisitorType"].astype(str)
    m = work["Month"].astype(str)

    out["Is_Returning"] = (v == "Returning_Visitor").astype(int)
    out["Is_New_Visitor"] = (v == "New_Visitor").astype(int)
    out["Is_Peak_Nov"] = (m == "Nov").astype(int)
    out["Is_Q4_Holiday"] = m.isin(["Oct", "Nov", "Dec"]).astype(int)
    out["Is_Low_Season"] = m.isin(["Feb", "Mar", "May"]).astype(int)

    total_pages = out["Administrative"] + out["Informational"] + out["ProductRelated"]
    total_dur = (
        out["Administrative_Duration"]
        + out["Informational_Duration"]
        + out["ProductRelated_Duration"]
    )
    out["Total_Pages"] = total_pages
    out["Total_Duration"] = total_dur
    out["Avg_Product_Duration"] = out["ProductRelated_Duration"] / out["ProductRelated"].clip(lower=1.0)
    out["Product_Share"] = out["ProductRelated"] / total_pages.clip(lower=1.0)
    out["Engagement_Score"] = np.log1p(total_dur) * (1.0 - out["ExitRates"])
    out["Has_PageValue"] = (out["PageValues"] > 0.0).astype(int)
    out["Log_PageValues"] = np.log1p(out["PageValues"])
    out["Cart_Conversion_Signal"] = out["PageValues"] * (1.0 - out["BounceRates"])
    out["PageValue_Per_Product"] = out["PageValues"] / out["ProductRelated"].clip(lower=1.0)
    out["Exit_Minus_Bounce"] = (out["ExitRates"] - out["BounceRates"]).clip(lower=0.0)
    out["Zero_Bounce_Flag"] = (out["BounceRates"] == 0.0).astype(int)
    out["Abandonment_Risk_Ratio"] = out["ProductRelated"] / (1.0 + out["PageValues"])

    return out[UCI_ENGINEERED_FEATURES]


def build_propensity_matrix(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Extract clean binary action matrix for the Customer Propensity clickstream models."""
    out = pd.DataFrame(index=df.index)
    for col in cols:
        if col in df.columns:
            out[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int).clip(0, 1)
        else:
            out[col] = 0
    return out[cols]


class QuadAnalyticsEnsemble:
    """Calibrated blend of XGBoost + LightGBM + sklearn GBDT + Logistic Regression."""

    def __init__(
        self,
        xgb_model: XGBClassifier,
        lgb_model: LGBMClassifier,
        gb_model: GradientBoostingClassifier,
        lr_model: LogisticRegression,
        scaler: StandardScaler,
        weights: tuple[float, float, float, float] = (0.35, 0.35, 0.20, 0.10),
        threshold: float = 0.35,
    ) -> None:
        self.xgb_model = xgb_model
        self.lgb_model = lgb_model
        self.gb_model = gb_model
        self.lr_model = lr_model
        self.scaler = scaler
        self.weights = tuple(float(w) for w in weights)
        self.threshold = float(threshold)
        self.classes_ = np.array([False, True])

    def predict_components(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        p_xgb = self.xgb_model.predict_proba(X)[:, 1]
        p_lgb = self.lgb_model.predict_proba(X)[:, 1]
        p_gb = self.gb_model.predict_proba(X.to_numpy(dtype=float))[:, 1]
        p_lr = self.lr_model.predict_proba(self.scaler.transform(X))[:, 1]
        w0, w1, w2, w3 = self.weights
        p_blend = np.clip(w0 * p_xgb + w1 * p_lgb + w2 * p_gb + w3 * p_lr, 0.0, 1.0)
        return {
            "xgb": p_xgb,
            "lgb": p_lgb,
            "gb": p_gb,
            "lr": p_lr,
            "blend": p_blend,
        }

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        buy_p = self.predict_components(X)["blend"]
        return np.column_stack([1.0 - buy_p, buy_p])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.predict_proba(X)[:, 1] >= self.threshold


class DualSignalConversionEngine:
    """Production real-world predictor supporting GA analytics, clickstream events, or both."""

    def __init__(
        self,
        analytics_model: QuadAnalyticsEnsemble,
        clickstream_full_model: LGBMClassifier,
        clickstream_early_model: LGBMClassifier,
        clickstream_full_threshold: float = 0.45,
        clickstream_early_threshold: float = 0.20,
    ) -> None:
        self.analytics_model = analytics_model
        self.clickstream_full_model = clickstream_full_model
        self.clickstream_early_model = clickstream_early_model
        self.clickstream_full_threshold = float(clickstream_full_threshold)
        self.clickstream_early_threshold = float(clickstream_early_threshold)

    def predict_analytics_df(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        X = engineer_uci_features(df)
        probs = self.analytics_model.predict_proba(X)[:, 1]
        preds = probs >= self.analytics_model.threshold
        return preds, probs

    def predict_clickstream_df(
        self, df: pd.DataFrame, stage: str = "full"
    ) -> tuple[np.ndarray, np.ndarray]:
        if stage == "early":
            X = build_propensity_matrix(df, PROPENSITY_EARLY_FEATURES)
            probs = self.clickstream_early_model.predict_proba(X)[:, 1]
            preds = probs >= self.clickstream_early_threshold
            return preds, probs
        X = build_propensity_matrix(df, PROPENSITY_ALL_FEATURES)
        probs = self.clickstream_full_model.predict_proba(X)[:, 1]
        preds = probs >= self.clickstream_full_threshold
        return preds, probs
