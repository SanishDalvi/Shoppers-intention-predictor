# ShopPulse AI — Aero Drift Sneaker Shop & Live Conversion Predictor

A zero-backend, Vercel-ready interactive prototype combining a **3D Aero Drift sneaker storefront** with an **Aurora Liquid-Glass real-time purchase conversion forecast**, powered by an exported Dual-Signal ML engine running directly in the browser.

## Live Architecture

1. **Left Pane — Aero Drift Colourway Selector (`index.html`):**
   - 12 theme-synchronized sneaker colourways in a continuous circular loop (`←` / `→` arrows, wheel scroll, touch swipe, or autoplay).
   - Continuous 360° in-place turntable spin with interactive 3D pointer drag, optical blur + Z-depth transitions, X Size Guide, Y Wishlist, Shoe Technical Specs drawer, and sliding Shopping Bag drawer (`$132 -> $150` free shipping threshold).
2. **Right Pane — Aurora Conversion Forecast AI (`index.html`, `inference.js`, `model_data.js`):**
   - Theme-matched frosted liquid-glass cards dynamically tinted to the active sneaker colourway.
   - Highlights the real-time **Final Intention · Revenue** decision (`WILL BUY (Revenue = True)` / `NO PURCHASE (Revenue = False)`), self-drawing SVG session wave forecast, 10 weighted signal drivers, live behavioral sliders (`Sandbox`), and model benchmarks.
   - Zero server required: [inference.js](inference.js) runs exported trees and coefficients from [model_data.js](model_data.js) client-side with `0` mismatches vs Python (`12,205` UCI + `5,000` Clickstream rows).

---

## Verified Model Benchmarks

### Model A — Session Analytics Quad-Ensemble (`XGBoost + LightGBM + GBDT + LogisticRegression`)
Trained on `12,205` UCI Online Shoppers sessions (`28` engineered features, threshold `0.315` analytics-only / `0.35` dual-signal):

| Model | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1-Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline Decision Tree (Depth 4) | 0.8966 | — | 89.43% | 70.39% | 56.02% | 62.39% |
| **Refined Quad-Ensemble (28 features)** | **0.9372** | **0.7579** | **89.31%** | **63.60%** | **74.08%** | **68.44%** |

### Model B — 455K Clickstream Propensity Engine (`LightGBM`)
Trained on `455,401` real clickstream sessions (`364,320` train / `91,081` test):

| Stage | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1-Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pre-Checkout Early Intent (20 actions) | 0.9510 | 0.4029 | 93.00% | 34.42% | 73.87% | 46.96% |
| **Full-Session Clickstream (23 actions)** | **0.9974** | **0.9029** | **99.32%** | **86.78%** | **98.87%** | **92.44%** |

---

## Deploy Directly to Vercel

This repository excludes raw CSV datasets, `.joblib` weights, and `.venv/` via `.gitignore` and `.vercelignore` so Git pushes stay under **~0.6 MB** and Vercel serves the static site cleanly (`~480 KB`).

### Option A — Direct CLI Deploy
```powershell
npx vercel login
npx vercel --prod
```

### Option B — GitHub Auto-Deploy
- **Framework Preset:** `Other`
- **Root Directory:** `./`
- **Build Command:** *(none)*
- **Output Directory:** `.`

Core deployed web files: `index.html`, `inference.js`, `model_data.js`, `vercel.json`.

---

## Optional Offline Python Pipeline (`.venv`)

Raw CSVs (`datasets/`, `*.csv`) and `.joblib` binaries remain local and git-ignored. To retrain or run the optional Python API locally:

```powershell
# Retrain models & regenerate purchasing_intention_model.joblib
.\.venv\Scripts\python.exe train_refined_model.py

# Re-export JS model weights to model_data.js
.\.venv\Scripts\python.exe export_model.py

# Run production Python predictor HTTP API or CSV scorer
.\.venv\Scripts\python.exe real_world_predictor.py --serve --port 8080
```

