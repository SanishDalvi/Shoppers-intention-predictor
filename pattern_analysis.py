"""Comprehensive pattern discovery, clustering, and funnel diagnostics across all 4 e-commerce datasets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "datasets"
REPORT_PATH = BASE_DIR / "PATTERN_ANALYSIS_REPORT.md"


def analyze_uci_intention() -> tuple[list[str], dict]:
    df = pd.read_csv(BASE_DIR / "online_shoppers_intention_cleaned.csv")
    raw_df = pd.read_csv(BASE_DIR / "online_shoppers_intention.csv")
    lines = [
        "## 1. UCI Online Shoppers Purchasing Intention (`online_shoppers_intention_cleaned.csv`)",
        f"- **Raw rows:** `{len(raw_df):,}` | **Cleaned rows:** `{len(df):,}` (`{len(raw_df) - len(df)}` duplicate rows removed) | **Missing values:** `{int(df.isna().sum().sum())}`",
        f"- **Overall Conversion Rate (`Revenue = True`):** `{df['Revenue'].mean()*100:.2f}%` (`{int(df['Revenue'].sum()):,}` buyers vs `{int((~df['Revenue']).sum()):,}` non-buyers)",
        "",
        "### Key Behavioral Patterns",
    ]

    pv_bins = pd.cut(
        df["PageValues"],
        bins=[-0.01, 0.0, 5.0, 15.0, 30.0, 500.0],
        labels=["0.0 (No Cart/Goal)", "0.01–5.0", "5.0–15.0", "15.0–30.0", "30.0+"],
    )
    pv_tbl = df.groupby(pv_bins, observed=False)["Revenue"].agg(["count", "mean"])
    lines.append("**A. `PageValues` Conversion Thresholds:**")
    for tier, row in pv_tbl.iterrows():
        lines.append(f"- `{tier}`: `{int(row['count']):,}` sessions → **`{row['mean']*100:.2f}%` purchase rate**")

    b_bins = pd.cut(
        df["BounceRates"],
        bins=[-0.01, 0.0, 0.01, 0.03, 1.0],
        labels=["0.0% (No Bounce)", "0.01%–1%", "1%–3%", "> 3%"],
    )
    b_tbl = df.groupby(b_bins, observed=False)["Revenue"].agg(["count", "mean"])
    lines.append("\n**B. `BounceRates` Drop-off Pattern:**")
    for tier, row in b_tbl.iterrows():
        lines.append(f"- `{tier}`: `{int(row['count']):,}` sessions → **`{row['mean']*100:.2f}%` purchase rate**")

    e_bins = pd.cut(
        df["ExitRates"],
        bins=[-0.01, 0.015, 0.03, 0.06, 1.0],
        labels=["<= 1.5%", "1.5%–3%", "3%–6%", "> 6%"],
    )
    e_tbl = df.groupby(e_bins, observed=False)["Revenue"].agg(["count", "mean"])
    lines.append("\n**C. `ExitRates` Friction Pattern:**")
    for tier, row in e_tbl.iterrows():
        lines.append(f"- `{tier}`: `{int(row['count']):,}` sessions → **`{row['mean']*100:.2f}%` purchase rate**")

    m_tbl = df.groupby("Month")["Revenue"].agg(["count", "mean"]).sort_values("mean", ascending=False)
    lines.append("\n**D. Monthly Seasonality (Highest to Lowest Conversion):**")
    for m, row in m_tbl.iterrows():
        lines.append(f"- `{m}`: `{int(row['count']):,}` sessions → **`{row['mean']*100:.2f}%` purchase rate**")

    v_tbl = df.groupby("VisitorType")["Revenue"].agg(["count", "mean"]).sort_values("mean", ascending=False)
    lines.append("\n**E. Visitor Type & Weekend Patterns:**")
    for vt, row in v_tbl.iterrows():
        lines.append(f"- `VisitorType = {vt}`: `{int(row['count']):,}` sessions → **`{row['mean']*100:.2f}%` purchase rate**")
    wk_tbl = df.groupby("Weekend")["Revenue"].agg(["count", "mean"])
    for wk, row in wk_tbl.iterrows():
        lines.append(f"- `Weekend = {wk}`: `{int(row['count']):,}` sessions → **`{row['mean']*100:.2f}%` purchase rate**")

    # Cart Abandoners vs Converters & Zero-PageValue Surprise Buyers
    zero_pv = df[df["PageValues"] == 0]
    pos_pv = df[df["PageValues"] > 0]
    lines.append("\n**F. Two-Stage Funnel & Hidden Failure/Surprise Patterns:**")
    lines.append(
        f"- `PageValues == 0`: `{len(zero_pv):,}` sessions (`{len(zero_pv)/len(df)*100:.1f}%`) → **`{zero_pv['Revenue'].mean()*100:.2f}%`** convert (`{int(zero_pv['Revenue'].sum())}` surprise buyers)"
    )
    lines.append(
        f"- `PageValues > 0`: `{len(pos_pv):,}` sessions (`{len(pos_pv)/len(df)*100:.1f}%`) → **`{pos_pv['Revenue'].mean()*100:.2f}%`** convert (`{int((~pos_pv['Revenue']).sum()):,}` cart abandoners)"
    )

    ab_med = pos_pv.groupby("Revenue")[["PageValues", "ExitRates", "BounceRates", "ProductRelated", "ProductRelated_Duration", "Administrative_Duration"]].median()
    lines.append(
        f"- **Why Cart Abandoners Drop (`PageValues > 0`):** Abandoner median `PageValues = {ab_med.loc[False, 'PageValues']:.2f}`, `ExitRates = {ab_med.loc[False, 'ExitRates']*100:.2f}%`, `ProductRelated = {ab_med.loc[False, 'ProductRelated']:.0f}` vs Converter median `PageValues = {ab_med.loc[True, 'PageValues']:.2f}`, `ExitRates = {ab_med.loc[True, 'ExitRates']*100:.2f}%`, `ProductRelated = {ab_med.loc[True, 'ProductRelated']:.0f}`."
    )

    zb_med = zero_pv.groupby("Revenue")[["ProductRelated", "ProductRelated_Duration", "ExitRates", "BounceRates", "Administrative_Duration"]].median()
    lines.append(
        f"- **Zero-PageValue Buyers (`PageValues == 0`):** Buyer median `ProductRelated_Duration = {zb_med.loc[True, 'ProductRelated_Duration']:.0f}s` (`ExitRates = {zb_med.loc[True, 'ExitRates']*100:.2f}%`) vs Non-buyer median `{zb_med.loc[False, 'ProductRelated_Duration']:.0f}s` (`ExitRates = {zb_med.loc[False, 'ExitRates']*100:.2f}%`)."
    )

    # K-Means Behavioral Visitor Archetypes (Silhouette-selected)
    cluster_cols = [
        "Administrative_Duration",
        "Informational_Duration",
        "ProductRelated",
        "ProductRelated_Duration",
        "BounceRates",
        "ExitRates",
        "PageValues",
    ]
    X_cl = StandardScaler().fit_transform(np.log1p(df[cluster_cols].clip(lower=0.0)))
    best_k, best_sil, best_labels = 4, -1.0, None
    for k in (3, 4, 5):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        lbls = km.fit_predict(X_cl)
        sil = float(silhouette_score(X_cl, lbls, sample_size=3000, random_state=42))
        if sil > best_sil:
            best_sil, best_k, best_labels = sil, k, lbls

    df_cl = df.copy()
    df_cl["Cluster"] = best_labels
    lines.append(f"\n**G. Unsupervised K-Means Visitor Archetypes (`k = {best_k}`, silhouette = `{best_sil:.3f}`):**")
    cl_summary = df_cl.groupby("Cluster").agg(
        sessions=("Revenue", "count"),
        buy_rate=("Revenue", "mean"),
        med_pv=("PageValues", "median"),
        med_prod=("ProductRelated", "median"),
        med_dur=("ProductRelated_Duration", "median"),
        med_exit=("ExitRates", "median"),
        med_bounce=("BounceRates", "median"),
    ).sort_values("buy_rate", ascending=False)

    for cid, row in cl_summary.iterrows():
        if row["buy_rate"] >= 0.40:
            name = "Active Converters"
        elif row["med_bounce"] >= 0.03:
            name = "Quick Bouncers"
        elif row["med_dur"] >= 600:
            name = "Deep Researchers"
        else:
            name = "Casual Window Shoppers"
        lines.append(
            f"- **Cluster {cid} ({name}):** `{int(row['sessions']):,}` sessions (`{row['sessions']/len(df)*100:.1f}%`) → **`{row['buy_rate']*100:.2f}%` conversion** | "
            f"medians: `PageValues={row['med_pv']:.1f}`, `ProdPages={row['med_prod']:.0f}`, `Duration={row['med_dur']:.0f}s`, `Exit={row['med_exit']*100:.1f}%`, `Bounce={row['med_bounce']*100:.1f}%`"
        )

    return lines, {"rows": len(df), "conv_rate": float(df["Revenue"].mean())}


def analyze_propensity() -> tuple[list[str], dict]:
    tr = pd.read_csv(DATA_DIR / "customer_propensity_train.csv")
    te = pd.read_csv(DATA_DIR / "customer_propensity_test.csv")

    lines = [
        "\n---\n## 2. Customer Propensity to Purchase (`customer_propensity_train.csv`)",
        f"- **Labeled training sessions:** `{len(tr):,}` | **Unlabeled competition scoring file (`customer_propensity_test.csv`):** `{len(te):,}` (excluded from lift stats because test `ordered` column is zero-padded)",
        f"- **Missing values:** `{int(tr.isna().sum().sum())}` | **Overall Purchase Rate (`ordered = 1`):** `{tr['ordered'].mean()*100:.2f}%` (`{int(tr['ordered'].sum()):,}` buyers)",
        "",
        "### Action-Level Conversion Lift (455,401 Real Sessions)",
    ]

    feature_cols = [c for c in tr.columns if c not in ("UserID", "ordered")]
    lifts = []
    for col in feature_cols:
        p1 = tr.loc[tr[col] == 1, "ordered"].mean()
        p0 = tr.loc[tr[col] == 0, "ordered"].mean()
        cnt1 = int((tr[col] == 1).sum())
        lift = (p1 / p0) if p0 > 0 else float("inf")
        lifts.append((col, cnt1, cnt1 / len(tr) * 100, p1 * 100, p0 * 100, lift))

    lifts.sort(key=lambda x: x[3], reverse=True)
    for col, cnt1, share, p1, p0, lift in lifts:
        lift_str = f"{lift:.1f}x" if lift < 10000 else "near-exclusive"
        lines.append(
            f"- `{col}` (`{cnt1:,}` / `{share:.1f}%` sessions): **`{p1:.2f}%`** buy rate when `1` vs `{p0:.2f}%` when `0` (`{lift_str}`)"
        )

    return lines, {"train_rows": len(tr), "train_conv": float(tr["ordered"].mean())}


def analyze_eshop_clickstream() -> list[str]:
    df = pd.read_csv(DATA_DIR / "e-shop clothing 2008.csv", sep=";")
    sess = df.groupby("session ID").agg(
        clicks=("order", "max"),
        avg_price=("price", "mean"),
        above_avg_price_ratio=("price 2", lambda s: (s == 1).mean()),
        unique_categories=("page 1 (main category)", "nunique"),
        max_page_depth=("page", "max"),
    )
    cat_map = {1: "Trousers", 2: "Skirts", 3: "Blouses", 4: "Sale"}
    cat_counts = df["page 1 (main category)"].map(cat_map).value_counts()

    lines = [
        "\n---\n## 3. UCI Clickstream Data for Online Shopping (`datasets/e-shop clothing 2008.csv`)",
        f"- **Total click events:** `{len(df):,}` across **`{len(sess):,}` unique sessions** | **Missing values:** `{int(df.isna().sum().sum())}`",
        f"- **Session depth (clicks per session):** median = `{sess['clicks'].median():.0f}`, mean = `{sess['clicks'].mean():.2f}`, 95th pct = `{sess['clicks'].quantile(0.95):.0f}`, max = `{sess['clicks'].max():.0f}`",
        f"- **Single-click bounce sessions (`clicks == 1`):** `{(sess['clicks'] == 1).sum():,}` (`{(sess['clicks'] == 1).mean()*100:.1f}%` of sessions)",
        f"- **Deep multi-category shoppers (`unique_categories >= 3`):** `{(sess['unique_categories'] >= 3).sum():,}` (`{(sess['unique_categories'] >= 3).mean()*100:.1f}%` of sessions)",
        "- **Category click distribution:** " + ", ".join(f"`{k}`: `{v:,}` ({v/len(df)*100:.1f}%)" for k, v in cat_counts.items()),
        f"- **Above-average priced product clicks (`price 2 = 1`):** `{(df['price 2'] == 1).mean()*100:.1f}%`",
    ]
    return lines


def analyze_customer_shopping_behavior() -> list[str]:
    df = pd.read_csv(DATA_DIR / "customer_shopping_behavior.csv")
    lines = [
        "\n---\n## 4. Customer Shopping Behavior (`datasets/customer_shopping_behavior.csv`)",
        f"- **Total customer purchase records:** `{len(df):,}` | **Missing values:** `{int(df.isna().sum().sum())}` (`Review Rating` nulls: `{int(df['Review Rating'].isna().sum())}`)",
        f"- **Average Spend:** `${df['Purchase Amount (USD)'].mean():.2f}` (range `${df['Purchase Amount (USD)'].min():.0f}`–`${df['Purchase Amount (USD)'].max():.0f}`)",
    ]
    sub_tbl = df.groupby("Subscription Status")["Purchase Amount (USD)"].agg(["count", "mean"])
    for k, r in sub_tbl.iterrows():
        lines.append(f"- `Subscription = {k}`: `{int(r['count']):,}` customers, avg spend `${r['mean']:.2f}`")
    disc_tbl = df.groupby("Discount Applied")["Purchase Amount (USD)"].agg(["count", "mean"])
    for k, r in disc_tbl.iterrows():
        lines.append(f"- `Discount Applied = {k}`: `{int(r['count']):,}` customers, avg spend `${r['mean']:.2f}`")
    freq_tbl = df.groupby("Frequency of Purchases")["Purchase Amount (USD)"].agg(["count", "mean"]).sort_values("mean", ascending=False)
    lines.append("- **Top Spend Cadence:** " + ", ".join(f"`{k}` (${r['mean']:.2f}, n={int(r['count'])})" for k, r in freq_tbl.head(3).iterrows()))
    return lines


def main() -> None:
    report_lines = [
        "# E-Commerce Shopper Behavior & Conversion Pattern Analysis",
        "",
        "Comprehensive pattern discovery across 4 real e-commerce datasets (`635,000+` combined rows/events).",
        "",
    ]
    l1, _ = analyze_uci_intention()
    l2, _ = analyze_propensity()
    l3 = analyze_eshop_clickstream()
    l4 = analyze_customer_shopping_behavior()

    report_lines.extend(l1 + l2 + l3 + l4)
    REPORT_PATH.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Saved full pattern report to '{REPORT_PATH.name}'.")
    print("\n".join(report_lines))


if __name__ == "__main__":
    main()
