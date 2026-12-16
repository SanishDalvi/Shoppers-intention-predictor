"""Production-ready Dual-Signal Shopper Purchasing Intention Predictor (API + CLI + HTTP Server)."""

from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

import model_pipeline as mp  # noqa: F401 - required to unpickle production bundle

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "purchasing_intention_model.joblib"


def recommend_action(prob: float, will_buy: bool, engaged: bool) -> dict[str, Any]:
    if will_buy:
        tier = "Very High" if prob >= 0.70 else "High"
        return {
            "segment": "High-Intent Buyer",
            "confidence_tier": tier,
            "recommended_action": "Unlock Express 1-Click Checkout & suppress margin-cutting discounts.",
            "actions": [
                "Enable Express 1-Click Checkout / priority shipping badge.",
                "Suppress 10% coupon popups to protect profit margins.",
            ],
        }
    if engaged or prob >= 0.12:
        return {
            "segment": "Hesitant Visitor",
            "confidence_tier": "Moderate",
            "recommended_action": "Arm exit-intent retention offer (10% coupon / free shipping) and surface reviews.",
            "actions": [
                "Trigger exit-intent 10% coupon or free-shipping offer on abandonment signal.",
                "Highlight warranty, shipping clarity, and customer reviews.",
            ],
        }
    return {
        "segment": "Casual Window Shopper",
        "confidence_tier": "Low",
        "recommended_action": "Keep browsing clean and highlight trending bestsellers.",
        "actions": [
            "Avoid aggressive discount popups on early browsing.",
            "Surface popular bestsellers and category shortcuts.",
        ],
    }


class ShopperIntentService:
    """Thread-safe production inference wrapper for single sessions, CSV batches, and REST APIs."""

    def __init__(self, model_path: Path | str = DEFAULT_MODEL_PATH) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model bundle not found at '{self.model_path}'. Run train_refined_model.py first."
            )
        self.bundle = joblib.load(self.model_path)
        self.engine: mp.DualSignalConversionEngine = self.bundle["engine"]

    def predict_session(
        self,
        analytics: dict[str, Any] | None = None,
        clickstream: dict[str, Any] | None = None,
        stage: str = "auto",
    ) -> dict[str, Any]:
        """Predict conversion from GA analytics metrics, storefront click flags, or both."""
        if not analytics and not clickstream:
            raise ValueError("Provide at least one of 'analytics' or 'clickstream' input dictionaries.")

        result: dict[str, Any] = {"models": {}}
        probs: list[tuple[float, float]] = []
        engaged = False

        if analytics:
            df_a = pd.DataFrame([analytics])
            preds_a, probs_a = self.engine.predict_analytics_df(df_a)
            p_a = float(probs_a[0])
            pred_a = bool(preds_a[0])
            eng_df = mp.engineer_uci_features(df_a).iloc[0]
            engaged = engaged or bool(
                eng_df["PageValues"] > 0
                or eng_df["Total_Duration"] >= 90
                or eng_df["ProductRelated"] >= 3
            )
            result["models"]["analytics_quad_ensemble"] = {
                "probability": round(p_a, 6),
                "will_buy": pred_a,
                "threshold": self.engine.analytics_model.threshold,
            }
            probs.append((p_a, 0.55))

        if clickstream:
            df_c = pd.DataFrame([clickstream])
            use_stage = stage
            if use_stage == "auto":
                has_checkout = any(
                    int(clickstream.get(k, 0) or 0) == 1
                    for k in ("saw_checkout", "checked_delivery_detail", "sign_in")
                )
                use_stage = "full" if has_checkout else "early"

            preds_c, probs_c = self.engine.predict_clickstream_df(df_c, stage=use_stage)
            p_c = float(probs_c[0])
            pred_c = bool(preds_c[0])
            engaged = engaged or any(
                int(clickstream.get(k, 0) or 0) == 1
                for k in ("basket_add_detail", "basket_add_list", "basket_icon_click", "detail_wishlist_add")
            )
            result["models"][f"clickstream_{use_stage}_lgbm"] = {
                "probability": round(p_c, 6),
                "will_buy": pred_c,
                "stage": use_stage,
                "threshold": (
                    self.engine.clickstream_full_threshold
                    if use_stage == "full"
                    else self.engine.clickstream_early_threshold
                ),
            }
            probs.append((p_c, 0.45))

        if len(probs) == 1:
            final_prob = probs[0][0]
            if analytics:
                final_thr = self.engine.analytics_model.threshold
            else:
                key = next(iter(result["models"].values()))
                final_thr = float(key["threshold"])
        else:
            total_w = sum(w for _, w in probs)
            final_prob = sum(p * w for p, w in probs) / total_w
            final_thr = 0.35

        will_buy = bool(final_prob >= final_thr)
        rec = recommend_action(final_prob, will_buy, engaged)
        result.update(
            {
                "will_buy": will_buy,
                "purchase_probability": round(final_prob, 6),
                "purchase_probability_pct": round(final_prob * 100.0, 2),
                "decision_threshold": round(final_thr, 4),
                **rec,
            }
        )
        return result

    def predict_dataframe(self, df: pd.DataFrame, mode: str = "analytics") -> pd.DataFrame:
        out = df.copy()
        if mode == "analytics":
            preds, probs = self.engine.predict_analytics_df(df)
            out["predicted_revenue"] = preds
            out["purchase_probability"] = probs.round(6)
        elif mode in ("clickstream_full", "clickstream_early"):
            stage = "full" if mode == "clickstream_full" else "early"
            preds, probs = self.engine.predict_clickstream_df(df, stage=stage)
            out["predicted_ordered"] = preds.astype(int)
            out["purchase_probability"] = probs.round(6)
        else:
            raise ValueError(f"Unsupported mode: {mode}")
        return out


def serve_http(service: ShopperIntentService, host: str = "127.0.0.1", port: int = 8080) -> None:
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, indent=2).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "algorithm": service.bundle.get("algorithm"),
                        "analytics_metrics": service.bundle.get("analytics_metrics"),
                        "clickstream_metrics": service.bundle.get("clickstream_metrics"),
                    },
                )
            else:
                self._send_json(404, {"error": "Use GET /health or POST /predict"})

        def do_POST(self) -> None:
            if self.path != "/predict":
                self._send_json(404, {"error": "Endpoint not found. Use POST /predict"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                body = json.loads(raw.decode("utf-8"))
                if "analytics" in body or "clickstream" in body:
                    res = service.predict_session(
                        analytics=body.get("analytics"),
                        clickstream=body.get("clickstream"),
                        stage=body.get("stage", "auto"),
                    )
                else:
                    # Direct flat dict convenience
                    res = service.predict_session(analytics=body)
                self._send_json(200, res)
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"ShopPulse Real-World Inference API listening on http://{host}:{port} (GET /health, POST /predict)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description="ShopPulse AI Real-World Production Predictor")
    parser.add_argument("--json", type=str, help="JSON payload string with 'analytics' and/or 'clickstream' keys.")
    parser.add_argument("--csv", type=str, help="Input CSV path for batch scoring.")
    parser.add_argument("--out", type=str, default="scored_output.csv", help="Output CSV path when using --csv.")
    parser.add_argument(
        "--mode",
        choices=["analytics", "clickstream_full", "clickstream_early"],
        default="analytics",
        help="Model mode for --csv batch scoring.",
    )
    parser.add_argument("--serve", action="store_true", help="Run built-in HTTP JSON prediction server.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    service = ShopperIntentService()

    if args.serve:
        serve_http(service, host=args.host, port=args.port)
        return

    if args.json:
        payload = json.loads(args.json)
        if "analytics" in payload or "clickstream" in payload:
            out = service.predict_session(
                analytics=payload.get("analytics"),
                clickstream=payload.get("clickstream"),
                stage=payload.get("stage", "auto"),
            )
        else:
            out = service.predict_session(analytics=payload)
        print(json.dumps(out, indent=2))
        return

    if args.csv:
        df = pd.read_csv(args.csv)
        scored = service.predict_dataframe(df, mode=args.mode)
        scored.to_csv(args.out, index=False)
        print(f"Scored {len(scored):,} rows using mode='{args.mode}' -> saved '{args.out}'.")
        return

    # Quick demo sanity check when invoked with no flags
    sample = service.predict_session(
        analytics={
            "PageValues": 18.5,
            "ProductRelated": 12,
            "ProductRelated_Duration": 540,
            "Administrative": 1,
            "Administrative_Duration": 25,
            "BounceRates": 0.0,
            "ExitRates": 0.015,
            "Month": "Nov",
            "VisitorType": "Returning_Visitor",
        },
        clickstream={
            "basket_add_detail": 1,
            "basket_icon_click": 1,
            "returning_user": 1,
            "device_computer": 1,
        },
    )
    print(json.dumps(sample, indent=2))


if __name__ == "__main__":
    main()

