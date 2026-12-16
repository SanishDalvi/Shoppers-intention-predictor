/**
 * ShopPulse AI — Dual-Signal Real-World Inference Engine.
 * Matches Python XGBoost (< f32), LightGBM (<= f64), sklearn GBDT (<= f32), and LR exactly.
 */
(function (global) {
  "use strict";

  function getModelData() {
    if (!global.SHOPPULSE_MODEL) {
      throw new Error("SHOPPULSE_MODEL bundle is not loaded. Ensure model_data.js is included.");
    }
    return global.SHOPPULSE_MODEL;
  }

  function sigmoid(z) {
    if (z >= 0) {
      const e = Math.exp(-z);
      return 1 / (1 + e);
    }
    const e = Math.exp(z);
    return e / (1 + e);
  }

  function evalXgbTrees(xgbObj, vec) {
    let raw = xgbObj.initRaw;
    const trees = xgbObj.trees;
    for (let t = 0; t < trees.length; t++) {
      const arr = trees[t];
      let idx = 0;
      while (true) {
        const n = arr[idx];
        if (n[0] === -1) {
          raw += n[4];
          break;
        }
        idx = Math.fround(vec[n[0]]) < n[1] ? n[2] : n[3];
      }
    }
    return sigmoid(raw);
  }

  function evalLgbTrees(trees, vec) {
    let raw = 0;
    for (let t = 0; t < trees.length; t++) {
      const arr = trees[t];
      let idx = 0;
      while (true) {
        const n = arr[idx];
        if (n[0] === -1) {
          raw += n[4];
          break;
        }
        idx = Number(vec[n[0]]) <= n[1] ? n[2] : n[3];
      }
    }
    return sigmoid(raw);
  }

  function evalGbTrees(gbObj, vec) {
    let raw = gbObj.initRaw;
    const lr = gbObj.learningRate;
    const trees = gbObj.trees;
    for (let t = 0; t < trees.length; t++) {
      const arr = trees[t];
      let idx = 0;
      while (true) {
        const n = arr[idx];
        if (n[0] === -1) {
          raw += lr * n[4];
          break;
        }
        idx = Math.fround(vec[n[0]]) <= n[1] ? n[2] : n[3];
      }
    }
    return sigmoid(raw);
  }

  function evalLr(lrObj, vec) {
    let z = lrObj.intercept;
    for (let i = 0; i < vec.length; i++) {
      z += lrObj.coef[i] * ((vec[i] - lrObj.mean[i]) / lrObj.scale[i]);
    }
    return sigmoid(z);
  }

  function engineerUciFeatureMap(rawInput) {
    const num = (k, def = 0) => {
      const v = Number(rawInput[k]);
      return Number.isFinite(v) && v >= 0 ? v : def;
    };

    const Administrative = num("Administrative", 0);
    const Administrative_Duration = num("Administrative_Duration", 0);
    const Informational = num("Informational", 0);
    const Informational_Duration = num("Informational_Duration", 0);
    const ProductRelated = num("ProductRelated", 0);
    const ProductRelated_Duration = num("ProductRelated_Duration", 0);
    const BounceRates = Math.min(1, num("BounceRates", 0.02));
    const ExitRates = Math.min(1, num("ExitRates", 0.04));
    const PageValues = num("PageValues", 0);
    const SpecialDay = Math.min(1, num("SpecialDay", 0));

    const weekendRaw = rawInput.Weekend;
    const Weekend =
      weekendRaw === true ||
      weekendRaw === 1 ||
      String(weekendRaw).toLowerCase() === "true" ||
      String(weekendRaw) === "1"
        ? 1
        : 0;

    const visitor = String(rawInput.VisitorType || "Returning_Visitor");
    const month = String(rawInput.Month || "Nov");

    const Is_Returning = visitor === "Returning_Visitor" ? 1 : 0;
    const Is_New_Visitor = visitor === "New_Visitor" ? 1 : 0;
    const Is_Peak_Nov = month === "Nov" ? 1 : 0;
    const Is_Q4_Holiday = month === "Oct" || month === "Nov" || month === "Dec" ? 1 : 0;
    const Is_Low_Season = month === "Feb" || month === "Mar" || month === "May" ? 1 : 0;

    const Total_Pages = Administrative + Informational + ProductRelated;
    const Total_Duration = Administrative_Duration + Informational_Duration + ProductRelated_Duration;
    const Avg_Product_Duration = ProductRelated_Duration / Math.max(1, ProductRelated);
    const Product_Share = ProductRelated / Math.max(1, Total_Pages);
    const Engagement_Score = Math.log1p(Math.max(0, Total_Duration)) * (1 - ExitRates);
    const Has_PageValue = PageValues > 0 ? 1 : 0;
    const Log_PageValues = Math.log1p(Math.max(0, PageValues));
    const Cart_Conversion_Signal = PageValues * (1 - BounceRates);
    const PageValue_Per_Product = PageValues / Math.max(1, ProductRelated);
    const Exit_Minus_Bounce = Math.max(0, ExitRates - BounceRates);
    const Zero_Bounce_Flag = BounceRates === 0 ? 1 : 0;
    const Abandonment_Risk_Ratio = ProductRelated / (1 + PageValues);

    return {
      Administrative,
      Administrative_Duration,
      Informational,
      Informational_Duration,
      ProductRelated,
      ProductRelated_Duration,
      BounceRates,
      ExitRates,
      PageValues,
      SpecialDay,
      Weekend,
      Is_Returning,
      Is_New_Visitor,
      Is_Peak_Nov,
      Is_Q4_Holiday,
      Is_Low_Season,
      Total_Pages,
      Total_Duration,
      Avg_Product_Duration,
      Product_Share,
      Engagement_Score,
      Has_PageValue,
      Log_PageValues,
      Cart_Conversion_Signal,
      PageValue_Per_Product,
      Exit_Minus_Bounce,
      Zero_Bounce_Flag,
      Abandonment_Risk_Ratio,
    };
  }

  function buildSignalDrivers(feat, clickEvents) {
    const drivers = [];

    if (feat.PageValues > 10) {
      drivers.push({
        label: "Strong Cart / Checkout Value",
        detail: "PageValues = " + feat.PageValues.toFixed(1) + " (sessions > 15 convert at 58–78%)",
        impact: "positive",
      });
    } else if (feat.PageValues > 0) {
      drivers.push({
        label: "Active Funnel Intent",
        detail: "PageValues = " + feat.PageValues.toFixed(1) + " (56.3% base buy rate when > 0)",
        impact: "positive",
      });
    } else {
      drivers.push({
        label: "Zero PageValue Regime",
        detail: "PageValues = 0.0 (3.91% baseline unless deep browsing pushes odds)",
        impact: "negative",
      });
    }

    if (clickEvents) {
      if (clickEvents.saw_checkout || clickEvents.checked_delivery_detail) {
        drivers.push({
          label: "High-Lift Checkout Clickstream Action",
          detail: "Delivery/Checkout clicks show 52–66% conversion in 455K real sessions",
          impact: "positive",
        });
      } else if (clickEvents.basket_add_detail || clickEvents.basket_icon_click) {
        drivers.push({
          label: "Basket Interaction Detected",
          detail: "Cart clicks deliver ~22–24x conversion lift over non-cart sessions",
          impact: "positive",
        });
      } else if (clickEvents.detail_wishlist_add || clickEvents.checked_returns_detail) {
        drivers.push({
          label: "Pre-Purchase Evaluation Signal",
          detail: "Wishlist/Returns/Image inspection indicates active buying consideration",
          impact: "positive",
        });
      }
    }

    if (feat.BounceRates <= 0.005) {
      drivers.push({
        label: "Multi-Page Engagement Confirmed",
        detail: "Zero/low bounce (" + (feat.BounceRates * 100).toFixed(1) + "%)",
        impact: "positive",
      });
    } else if (feat.BounceRates >= 0.04) {
      drivers.push({
        label: "Elevated Bounce Risk",
        detail: "BounceRates = " + (feat.BounceRates * 100).toFixed(1) + "% (>3% converts at only 2.65%)",
        impact: "negative",
      });
    }

    if (feat.ExitRates <= 0.02) {
      drivers.push({
        label: "Smooth Funnel Progression",
        detail: "ExitRates = " + (feat.ExitRates * 100).toFixed(1) + "% (<=1.5% converts at 26.5%)",
        impact: "positive",
      });
    } else if (feat.ExitRates >= 0.06) {
      drivers.push({
        label: "Exit Friction Detected",
        detail: "ExitRates = " + (feat.ExitRates * 100).toFixed(1) + "% (>6% converts at 2.2%)",
        impact: "negative",
      });
    }

    if (feat.Abandonment_Risk_Ratio > 30 && feat.PageValues > 0) {
      drivers.push({
        label: "Comparison Paralysis / Abandon Risk",
        detail: "High page count (" + Math.round(feat.ProductRelated) + ") vs moderate PageValue",
        impact: "negative",
      });
    }

    if (feat.Is_Peak_Nov) {
      drivers.push({
        label: "Peak November Traffic",
        detail: "Nov converts highest (25.5%) vs Feb (1.7%) / May (11.0%)",
        impact: "positive",
      });
    }

    return drivers.slice(0, 5);
  }

  function classifyBusinessAction(feat, prediction, probPurchase, threshold) {
    if (prediction) {
      return {
        segmentKey: "buyer",
        segmentLabel: "High-Intent Buyer",
        headline: "Suppress Discounts & Unlock Express Checkout",
        storeBannerTitle: "Express 1-Click Checkout Unlocked",
        storeBannerSub: "Priority dispatch active — complete your order in seconds.",
        rationale:
          "Model predicts purchase (" +
          (probPurchase * 100).toFixed(1) +
          "% vs " +
          (threshold * 100).toFixed(1) +
          "% threshold). Protect profit margins by skipping discount coupons.",
        actions: [
          "Show Express 1-Click Checkout & fast delivery guarantee.",
          "Suppress margin-cutting coupon popups.",
        ],
      };
    }

    const isEngaged =
      feat.PageValues > 0 || feat.Total_Duration >= 80 || feat.ProductRelated >= 3 || probPurchase >= 0.12;
    if (isEngaged) {
      return {
        segmentKey: "hesitant",
        segmentLabel: "Hesitant Visitor",
        headline: "Arm Exit-Intent Rescue Offer (10% Off)",
        storeBannerTitle: "Free Shipping Over $99 · Compare & Save",
        storeBannerSub:
          "Researching closely? Free 30-day returns & 2-year warranty included.",
        rationale:
          "Engaged browsing session (" +
          (probPurchase * 100).toFixed(1) +
          "% odds) without finalized purchase commitment. Arm exit-intent 10% offer.",
        actions: [
          "Trigger exit-intent 10% coupon modal (STAY10) if shopper hesitates.",
          "Highlight warranty, shipping clarity, and verified customer reviews.",
        ],
      };
    }

    return {
      segmentKey: "casual",
      segmentLabel: "Casual Window Shopper",
      headline: "Keep Storefront Clean & Spotlight Bestsellers",
      storeBannerTitle: "Trending Bestsellers This Week",
      storeBannerSub: "Explore top-rated audio, wearables, and workspace gear.",
      rationale:
        "Early landing or high bounce/exit signals (" +
        (probPurchase * 100).toFixed(1) +
        "% odds). Keep discovery distraction-free.",
      actions: [
        "Avoid intrusive popups on initial landing.",
        "Encourage product clicks and spec exploration.",
      ],
    };
  }

  function predictAnalyticsOnly(rawInput) {
    const model = getModelData();
    const ana = model.analytics;
    const featMap = engineerUciFeatureMap(rawInput);
    const vec = model.featureNames.map((name) => featMap[name]);

    const pXgb = evalXgbTrees(ana.xgb, vec);
    const pLgb = evalLgbTrees(ana.lgb.trees, vec);
    const pGb = evalGbTrees(ana.gb, vec);
    const pLr = evalLr(ana.lr, vec);

    const w = ana.weights;
    const probAnalytics = Math.max(
      0,
      Math.min(1, w[0] * pXgb + w[1] * pLgb + w[2] * pGb + w[3] * pLr)
    );
    return { featMap, pXgb, pLgb, pGb, pLr, probAnalytics };
  }

  function predictClickstreamOnly(clickEvents, stage = "auto") {
    const model = getModelData();
    const cs = model.clickstream;
    const hasCheckout =
      Boolean(clickEvents.saw_checkout) ||
      Boolean(clickEvents.checked_delivery_detail) ||
      Boolean(clickEvents.sign_in);
    const useStage = stage === "auto" ? (hasCheckout ? "full" : "early") : stage;
    const cols = useStage === "full" ? cs.fullFeatures : cs.earlyFeatures;
    const trees = useStage === "full" ? cs.fullTrees : cs.earlyTrees;
    const threshold = useStage === "full" ? cs.fullThreshold : cs.earlyThreshold;

    const vec = cols.map((c) => (clickEvents[c] ? 1 : 0));
    const prob = evalLgbTrees(trees, vec);
    return { stage: useStage, prob, threshold, prediction: prob >= threshold };
  }

  function predictSession(rawInput, clickEvents = null) {
    const model = getModelData();
    const anaRes = predictAnalyticsOnly(rawInput);
    const featMap = anaRes.featMap;

    let probClickstream = null;
    let clickStage = null;
    let finalProb = anaRes.probAnalytics;
    let threshold = model.analytics.threshold;

    if (clickEvents) {
      const csRes = predictClickstreamOnly(clickEvents, "auto");
      probClickstream = csRes.prob;
      clickStage = csRes.stage;
      finalProb = Math.max(0, Math.min(1, 0.55 * anaRes.probAnalytics + 0.45 * csRes.prob));
      threshold = 0.35;
    }

    const prediction = finalProb >= threshold;

    return {
      prediction,
      probabilityPurchase: finalProb,
      probabilityBrowse: 1 - finalProb,
      probAnalytics: anaRes.probAnalytics,
      probClickstream,
      clickStage,
      probXgb: anaRes.pXgb,
      probLgb: anaRes.pLgb,
      probGb: anaRes.pGb,
      probLr: anaRes.pLr,
      threshold,
      rawSession: {
        Administrative: featMap.Administrative,
        Administrative_Duration: featMap.Administrative_Duration,
        Informational: featMap.Informational,
        Informational_Duration: featMap.Informational_Duration,
        ProductRelated: featMap.ProductRelated,
        ProductRelated_Duration: featMap.ProductRelated_Duration,
        BounceRates: featMap.BounceRates,
        ExitRates: featMap.ExitRates,
        PageValues: featMap.PageValues,
        SpecialDay: featMap.SpecialDay,
        Month: String(rawInput.Month || "Nov"),
        VisitorType: String(rawInput.VisitorType || "Returning_Visitor"),
        Weekend: Boolean(featMap.Weekend),
      },
      engineered: featMap,
      signalDrivers: buildSignalDrivers(featMap, clickEvents),
      businessAction: classifyBusinessAction(featMap, prediction, finalProb, threshold),
    };
  }

  function parseCsvLine(line) {
    const out = [];
    let cur = "";
    let inQuotes = false;
    for (let i = 0; i < line.length; i++) {
      const ch = line[i];
      if (ch === '"') {
        if (inQuotes && line[i + 1] === '"') {
          cur += '"';
          i++;
        } else {
          inQuotes = !inQuotes;
        }
      } else if (ch === "," && !inQuotes) {
        out.push(cur.trim());
        cur = "";
      } else {
        cur += ch;
      }
    }
    out.push(cur.trim());
    return out;
  }

  function scoreBatchCsv(csvText) {
    const lines = csvText
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter((l) => l.length > 0);

    if (lines.length < 2) {
      throw new Error("CSV must include a header row and at least one session row.");
    }

    const headers = parseCsvLine(lines[0]);
    const isClickstreamCsv = headers.includes("basket_add_detail") && headers.includes("saw_checkout");
    const requiredCore = ["PageValues", "ProductRelated_Duration", "ExitRates", "ProductRelated", "BounceRates"];
    if (!isClickstreamCsv) {
      for (const col of requiredCore) {
        if (!headers.includes(col)) {
          throw new Error("Missing required column: " + col);
        }
      }
    }

    const colIdx = {};
    headers.forEach((h, i) => {
      colIdx[h] = i;
    });
    const revIdx = headers.indexOf("Revenue");
    const ordIdx = headers.indexOf("ordered");

    const rows = [];
    const counts = { buyer: 0, hesitant: 0, casual: 0 };
    let matchesGroundTruth = 0;
    let groundTruthTotal = 0;

    for (let i = 1; i < lines.length; i++) {
      const cols = parseCsvLine(lines[i]);
      if (cols.length < headers.length) continue;

      const getVal = (name, fallback) => {
        const p = colIdx[name];
        return p !== undefined && cols[p] !== undefined && cols[p] !== "" ? cols[p] : fallback;
      };

      let res;
      if (isClickstreamCsv) {
        const ev = {};
        for (const c of getModelData().clickstream.fullFeatures) {
          ev[c] = Number(getVal(c, 0)) === 1 ? 1 : 0;
        }
        const csOut = predictClickstreamOnly(ev, "full");
        res = {
          prediction: csOut.prediction,
          probabilityPurchase: csOut.prob,
          rawSession: { PageValues: 0, ProductRelated: 0, ProductRelated_Duration: 0, Administrative_Duration: 0, Informational_Duration: 0, ExitRates: 0, BounceRates: 0, VisitorType: ev.returning_user ? "Returning_Visitor" : "New_Visitor", Month: "Nov" },
          businessAction: classifyBusinessAction({ PageValues: 0, Total_Duration: 0, ProductRelated: 0 }, csOut.prediction, csOut.prob, csOut.threshold),
        };
      } else {
        const rawSession = {
          Administrative: parseFloat(getVal("Administrative", 0)) || 0,
          Administrative_Duration: parseFloat(getVal("Administrative_Duration", 0)) || 0,
          Informational: parseFloat(getVal("Informational", 0)) || 0,
          Informational_Duration: parseFloat(getVal("Informational_Duration", 0)) || 0,
          ProductRelated: parseFloat(getVal("ProductRelated", 0)) || 0,
          ProductRelated_Duration: parseFloat(getVal("ProductRelated_Duration", 0)) || 0,
          BounceRates: parseFloat(getVal("BounceRates", 0)) || 0,
          ExitRates: parseFloat(getVal("ExitRates", 0)) || 0,
          PageValues: parseFloat(getVal("PageValues", 0)) || 0,
          SpecialDay: parseFloat(getVal("SpecialDay", 0)) || 0,
          Month: getVal("Month", "Nov"),
          VisitorType: getVal("VisitorType", "Returning_Visitor"),
          Weekend: getVal("Weekend", "False"),
        };
        res = predictSession(rawSession, null);
      }

      counts[res.businessAction.segmentKey]++;
      let actual = null;
      const targetIdx = revIdx !== -1 ? revIdx : ordIdx;
      if (targetIdx !== -1 && cols[targetIdx] !== undefined && cols[targetIdx] !== "") {
        const raw = cols[targetIdx].toLowerCase();
        if (raw === "true" || raw === "1") actual = true;
        else if (raw === "false" || raw === "0") actual = false;
        if (actual !== null) {
          groundTruthTotal++;
          if (actual === res.prediction) matchesGroundTruth++;
        }
      }

      rows.push({
        rowNumber: i,
        rawSession: res.rawSession,
        prediction: res.prediction,
        probabilityPurchase: res.probabilityPurchase,
        segment: res.businessAction.segmentLabel,
        recommendedAction: res.businessAction.headline,
        actualRevenue: actual,
      });
    }

    return {
      totalRows: rows.length,
      counts,
      groundTruthTotal,
      groundTruthAccuracy: groundTruthTotal > 0 ? matchesGroundTruth / groundTruthTotal : null,
      rows,
    };
  }

  function exportScoredCsv(scoredResult) {
    const cols = [
      "Row",
      "PageValues",
      "ProductRelated",
      "ProductRelated_Duration",
      "Administrative_Duration",
      "Informational_Duration",
      "ExitRates",
      "BounceRates",
      "VisitorType",
      "Month",
      "Predicted_Revenue",
      "Purchase_Probability_Pct",
      "Visitor_Segment",
      "Recommended_Action",
    ];
    if (scoredResult.groundTruthTotal > 0) cols.push("Actual_Revenue");

    const lines = [cols.join(",")];
    for (const r of scoredResult.rows) {
      const s = r.rawSession;
      const vals = [
        r.rowNumber,
        s.PageValues,
        s.ProductRelated,
        s.ProductRelated_Duration,
        s.Administrative_Duration,
        s.Informational_Duration,
        s.ExitRates,
        s.BounceRates,
        s.VisitorType,
        s.Month,
        r.prediction ? "True" : "False",
        (r.probabilityPurchase * 100).toFixed(2),
        '"' + r.segment.replace(/"/g, '""') + '"',
        '"' + r.recommendedAction.replace(/"/g, '""') + '"',
      ];
      if (scoredResult.groundTruthTotal > 0) {
        vals.push(r.actualRevenue === null ? "" : r.actualRevenue ? "True" : "False");
      }
      lines.push(vals.join(","));
    }
    return lines.join("\n");
  }

  global.ShopPulseEngine = {
    getModelData,
    engineerUciFeatureMap,
    predictSession,
    predictClickstreamOnly,
    scoreBatchCsv,
    exportScoredCsv,
  };
})(window);
