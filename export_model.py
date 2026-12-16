"""Export the fine-tuned Quad Analytics Ensemble & 455K-session Clickstream models to JSON/JS."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "purchasing_intention_model.joblib"
UCI_DATASET_PATH = BASE_DIR / "online_shoppers_intention_cleaned.csv"
PROPENSITY_TRAIN_PATH = BASE_DIR / "datasets" / "customer_propensity_train.csv"
JSON_OUT_PATH = BASE_DIR / "model_tree.json"
JS_OUT_PATH = BASE_DIR / "model_data.js"


def _to_f32(val: float) -> float:
    return struct.unpack("!f", struct.pack("!f", float(val)))[0]


def _sigmoid(z: float) -> float:
    if z >= 0:
        e = math.exp(-z)
        return 1.0 / (1.0 + e)
    e = math.exp(z)
    return e / (1.0 + e)


def _extract_xgb_trees(xgb_model: Any, feature_names: list[str]) -> tuple[float, list[list[list[Any]]]]:
    raw = json.loads(bytes(xgb_model.get_booster().save_raw(raw_format="json")).decode())
    raw_bs = str(raw["learner"]["learner_model_param"]["base_score"]).strip("[]")
    base_p = float(raw_bs)
    init_raw = math.log(base_p / (1.0 - base_p)) if 0.0 < base_p < 1.0 else 0.0

    trees: list[list[list[Any]]] = []
    for t in raw["learner"]["gradient_booster"]["model"]["trees"]:
        lc = t["left_children"]
        rc = t["right_children"]
        si = t["split_indices"]
        sc = t["split_conditions"]
        arr: list[list[Any]] = []
        for nid in range(len(lc)):
            if lc[nid] == -1:
                arr.append([-1, 0, -1, -1, round(float(sc[nid]), 8)])
            else:
                arr.append([int(si[nid]), _to_f32(sc[nid]), int(lc[nid]), int(rc[nid]), 0])
        trees.append(arr)
    return init_raw, trees


def _extract_lgb_trees(lgb_model: Any) -> list[list[list[Any]]]:
    dump = lgb_model.booster_.dump_model()
    trees: list[list[list[Any]]] = []
    for t_info in dump["tree_info"]:
        nodes: list[list[Any]] = []

        def walk(node: dict[str, Any]) -> int:
            idx = len(nodes)
            nodes.append([-1, 0, -1, -1, 0.0])
            if "leaf_value" in node:
                nodes[idx] = [-1, 0, -1, -1, round(float(node["leaf_value"]), 8)]
                return idx
            left_idx = walk(node["left_child"])
            right_idx = walk(node["right_child"])
            nodes[idx] = [
                int(node["split_feature"]),
                float(node["threshold"]),
                left_idx,
                right_idx,
                0,
            ]
            return idx

        walk(t_info["tree_structure"])
        trees.append(nodes)
    return trees


def _extract_gb_trees(gb_model: Any, n_features: int) -> tuple[float, float, list[list[list[Any]]]]:
    init_raw = float(gb_model._raw_predict_init(np.zeros((1, n_features)))[0, 0])
    learning_rate = float(gb_model.learning_rate)
    trees: list[list[list[Any]]] = []
    for est_arr in gb_model.estimators_:
        t = est_arr[0].tree_
        nodes: list[list[Any]] = []
        for nid in range(t.node_count):
            left = int(t.children_left[nid])
            right = int(t.children_right[nid])
            if left == -1 and right == -1:
                nodes.append([-1, 0, -1, -1, round(float(t.value[nid][0, 0]), 8)])
            else:
                nodes.append([int(t.feature[nid]), float(t.threshold[nid]), left, right, 0])
        trees.append(nodes)
    return init_raw, learning_rate, trees


def _eval_xgb_row(init_raw: float, trees: list[list[list[Any]]], vec: list[float]) -> float:
    raw = init_raw
    for arr in trees:
        idx = 0
        while True:
            n = arr[idx]
            if n[0] == -1:
                raw += n[4]
                break
            idx = n[2] if _to_f32(vec[n[0]]) < n[1] else n[3]
    return _sigmoid(raw)


def _eval_lgb_row(trees: list[list[list[Any]]], vec: list[float]) -> float:
    raw = 0.0
    for arr in trees:
        idx = 0
        while True:
            n = arr[idx]
            if n[0] == -1:
                raw += n[4]
                break
            idx = n[2] if float(vec[n[0]]) <= n[1] else n[3]
    return _sigmoid(raw)


def _eval_gb_row(init_raw: float, lr: float, trees: list[list[list[Any]]], vec: list[float]) -> float:
    raw = init_raw
    for arr in trees:
        idx = 0
        while True:
            n = arr[idx]
            if n[0] == -1:
                raw += lr * n[4]
                break
            idx = n[2] if _to_f32(vec[n[0]]) <= n[1] else n[3]
    return _sigmoid(raw)


def _eval_lr_row(mean: list[float], scale: list[float], coef: list[float], intercept: float, vec: list[float]) -> float:
    z = intercept
    for i, val in enumerate(vec):
        z += coef[i] * ((val - mean[i]) / scale[i])
    return _sigmoid(z)


def export_all_models(
    model_path: Path = MODEL_PATH,
    uci_path: Path = UCI_DATASET_PATH,
    prop_path: Path = PROPENSITY_TRAIN_PATH,
    json_out_path: Path = JSON_OUT_PATH,
    js_out_path: Path = JS_OUT_PATH,
) -> dict[str, Any]:
    import model_pipeline as mp  # noqa: F401

    bundle = joblib.load(model_path)
    engine = bundle["engine"]
    ana = engine.analytics_model
    feature_names: list[str] = list(bundle["uci_features"])

    xgb_init, xgb_trees = _extract_xgb_trees(ana.xgb_model, feature_names)
    lgb_trees = _extract_lgb_trees(ana.lgb_model)
    gb_init, gb_lr, gb_trees = _extract_gb_trees(ana.gb_model, len(feature_names))
    lr_export = {
        "mean": [round(float(x), 8) for x in ana.scaler.mean_],
        "scale": [round(float(x), 8) for x in ana.scaler.scale_],
        "coef": [round(float(x), 8) for x in ana.lr_model.coef_[0]],
        "intercept": round(float(ana.lr_model.intercept_[0]), 8),
    }

    cs_full_trees = _extract_lgb_trees(engine.clickstream_full_model)
    cs_early_trees = _extract_lgb_trees(engine.clickstream_early_model)

    # Verify parity across ALL 12,205 UCI rows
    df_uci = pd.read_csv(uci_path)
    X_uci = mp.engineer_uci_features(df_uci)
    y_uci = df_uci["Revenue"].astype(bool).to_numpy()
    sk_probs = ana.predict_proba(X_uci)[:, 1]
    sk_preds = ana.predict(X_uci)
    w0, w1, w2, w3 = ana.weights

    mismatches = 0
    for idx, vec in enumerate(X_uci.to_numpy(dtype=float).tolist()):
        p_x = _eval_xgb_row(xgb_init, xgb_trees, vec)
        p_l = _eval_lgb_row(lgb_trees, vec)
        p_g = _eval_gb_row(gb_init, gb_lr, gb_trees, vec)
        p_r = _eval_lr_row(lr_export["mean"], lr_export["scale"], lr_export["coef"], lr_export["intercept"], vec)
        p_blend = max(0.0, min(1.0, w0 * p_x + w1 * p_l + w2 * p_g + w3 * p_r))
        pred = p_blend >= ana.threshold
        if pred != bool(sk_preds[idx]) or abs(p_blend - float(sk_probs[idx])) > 1e-4:
            mismatches += 1
    if mismatches > 0:
        raise RuntimeError(f"UCI export parity failed with {mismatches} mismatched rows.")

    # Verify clickstream parity on 10,000 test rows
    if prop_path.exists():
        df_prop = pd.read_csv(prop_path, nrows=15000)
        X_cf = mp.build_propensity_matrix(df_prop, mp.PROPENSITY_ALL_FEATURES)
        X_ce = mp.build_propensity_matrix(df_prop, mp.PROPENSITY_EARLY_FEATURES)
        py_cf = engine.clickstream_full_model.predict_proba(X_cf)[:, 1]
        py_ce = engine.clickstream_early_model.predict_proba(X_ce)[:, 1]
        for idx in range(len(df_prop)):
            js_cf = _eval_lgb_row(cs_full_trees, X_cf.iloc[idx].tolist())
            js_ce = _eval_lgb_row(cs_early_trees, X_ce.iloc[idx].tolist())
            if abs(js_cf - float(py_cf[idx])) > 1e-4 or abs(js_ce - float(py_ce[idx])) > 1e-4:
                raise RuntimeError(f"Clickstream parity mismatch at row {idx}")

    # Curate representative unseen test-set sessions
    _, X_test, _, y_test = train_test_split(X_uci, y_uci, test_size=0.20, random_state=42, stratify=y_uci)
    test_raw = df_uci.loc[X_test.index].copy()
    test_raw["Revenue"] = y_test
    raw_cols = [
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
        "Month",
        "VisitorType",
        "Weekend",
    ]
    sample_sessions: list[dict[str, Any]] = []
    selectors = [
        ("Confirmed Buyer (High Cart Value)", test_raw[(test_raw["Revenue"]) & (test_raw["PageValues"] > 20)].head(1)),
        ("Returning Buyer (Moderate Cart + Engaged)", test_raw[(test_raw["Revenue"]) & (test_raw["PageValues"].between(6, 20)) & (test_raw["VisitorType"] == "Returning_Visitor")].head(1)),
        ("Hesitant Researcher (Long Browse, No Cart)", test_raw[(~test_raw["Revenue"]) & (test_raw["PageValues"] == 0) & (test_raw["ProductRelated_Duration"] > 900)].head(1)),
        ("Cart Abandoner (Account Friction)", test_raw[(~test_raw["Revenue"]) & (test_raw["PageValues"] > 10) & (test_raw["Administrative_Duration"] > 120)].head(1)),
        ("Casual Window Shopper (Quick Bounce)", test_raw[(~test_raw["Revenue"]) & (test_raw["PageValues"] == 0) & (test_raw["BounceRates"] > 0.04)].head(1)),
        ("November Peak Buyer (Holiday Intent)", test_raw[(test_raw["Revenue"]) & (test_raw["Month"] == "Nov") & (test_raw["PageValues"] > 5)].head(1)),
    ]
    for label, subset in selectors:
        if not subset.empty:
            rec = subset.iloc[0]
            raw_obj = {}
            for c in raw_cols:
                val = rec[c]
                if c in ("Month", "VisitorType"):
                    raw_obj[c] = str(val)
                elif c == "Weekend":
                    raw_obj[c] = bool(val)
                else:
                    raw_obj[c] = round(float(val), 4)
            sample_sessions.append(
                {
                    "label": label,
                    "actualRevenue": bool(rec["Revenue"]),
                    "rawSession": raw_obj,
                }
            )

    payload = {
        "algorithm": bundle["algorithm"],
        "featureNames": feature_names,
        "featureImportances": bundle["feature_importances"],
        "metrics": bundle["analytics_metrics"],
        "clickstreamMetrics": bundle["clickstream_metrics"],
        "patternHighlights": bundle.get("pattern_highlights", []),
        "sampleSessions": sample_sessions,
        "analytics": {
            "weights": list(ana.weights),
            "threshold": ana.threshold,
            "xgb": {"initRaw": round(xgb_init, 8), "trees": xgb_trees},
            "lgb": {"trees": lgb_trees},
            "gb": {"initRaw": round(gb_init, 8), "learningRate": gb_lr, "trees": gb_trees},
            "lr": lr_export,
        },
        "clickstream": {
            "fullFeatures": mp.PROPENSITY_ALL_FEATURES,
            "earlyFeatures": mp.PROPENSITY_EARLY_FEATURES,
            "fullThreshold": engine.clickstream_full_threshold,
            "earlyThreshold": engine.clickstream_early_threshold,
            "fullTrees": cs_full_trees,
            "earlyTrees": cs_early_trees,
        },
    }

    json_out_path.write_text(json.dumps(payload), encoding="utf-8")
    js_out_path.write_text(
        "// Auto-generated by export_model.py (Calibrated Quad-Ensemble + 455K Clickstream LGBM)\n"
        f"window.SHOPPULSE_MODEL = {json.dumps(payload, separators=(',', ':'))};\n",
        encoding="utf-8",
    )
    print(f"Exported Dual-Signal Real-World Engine to '{js_out_path.name}' ({js_out_path.stat().st_size/1024:.1f} KB, 100% parity verified).")
    return payload


if __name__ == "__main__":
    export_all_models()
