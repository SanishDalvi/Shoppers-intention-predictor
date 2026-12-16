# E-Commerce Shopper Behavior & Conversion Pattern Analysis

Comprehensive pattern discovery across 4 real e-commerce datasets (`635,000+` combined rows/events).

## 1. UCI Online Shoppers Purchasing Intention (`online_shoppers_intention_cleaned.csv`)
- **Raw rows:** `12,330` | **Cleaned rows:** `12,205` (`125` duplicate rows removed) | **Missing values:** `0`
- **Overall Conversion Rate (`Revenue = True`):** `15.63%` (`1,908` buyers vs `10,297` non-buyers)

### Key Behavioral Patterns
**A. `PageValues` Conversion Thresholds:**
- `0.0 (No Cart/Goal)`: `9,475` sessions → **`3.91%` purchase rate**
- `0.01–5.0`: `458` sessions → **`35.37%` purchase rate**
- `5.0–15.0`: `822` sessions → **`45.26%` purchase rate**
- `15.0–30.0`: `631` sessions → **`58.16%` purchase rate**
- `30.0+`: `819` sessions → **`77.78%` purchase rate**

**B. `BounceRates` Drop-off Pattern:**
- `0.0% (No Bounce)`: `5,518` sessions → **`18.77%` purchase rate**
- `0.01%–1%`: `2,593` sessions → **`21.91%` purchase rate**
- `1%–3%`: `2,208` sessions → **`11.50%` purchase rate**
- `> 3%`: `1,886` sessions → **`2.65%` purchase rate**

**C. `ExitRates` Friction Pattern:**
- `<= 1.5%`: `3,352` sessions → **`26.46%` purchase rate**
- `1.5%–3%`: `3,711` sessions → **`18.97%` purchase rate**
- `3%–6%`: `2,885` sessions → **`9.25%` purchase rate**
- `> 6%`: `2,257` sessions → **`2.22%` purchase rate**

**D. Monthly Seasonality (Highest to Lowest Conversion):**
- `Nov`: `2,982` sessions → **`25.49%` purchase rate**
- `Oct`: `549` sessions → **`20.95%` purchase rate**
- `Sep`: `448` sessions → **`19.20%` purchase rate**
- `Aug`: `433` sessions → **`17.55%` purchase rate**
- `Jul`: `432` sessions → **`15.28%` purchase rate**
- `Dec`: `1,706` sessions → **`12.66%` purchase rate**
- `May`: `3,329` sessions → **`10.96%` purchase rate**
- `Mar`: `1,860` sessions → **`10.32%` purchase rate**
- `June`: `285` sessions → **`10.18%` purchase rate**
- `Feb`: `181` sessions → **`1.66%` purchase rate**

**E. Visitor Type & Weekend Patterns:**
- `VisitorType = New_Visitor`: `1,693` sessions → **`24.93%` purchase rate**
- `VisitorType = Other`: `81` sessions → **`19.75%` purchase rate**
- `VisitorType = Returning_Visitor`: `10,431` sessions → **`14.09%` purchase rate**
- `Weekend = False`: `9,346` sessions → **`15.08%` purchase rate**
- `Weekend = True`: `2,859` sessions → **`17.45%` purchase rate**

**F. Two-Stage Funnel & Hidden Failure/Surprise Patterns:**
- `PageValues == 0`: `9,475` sessions (`77.6%`) → **`3.91%`** convert (`370` surprise buyers)
- `PageValues > 0`: `2,730` sessions (`22.4%`) → **`56.34%`** convert (`1,192` cart abandoners)
- **Why Cart Abandoners Drop (`PageValues > 0`):** Abandoner median `PageValues = 10.46`, `ExitRates = 1.97%`, `ProductRelated = 47` vs Converter median `PageValues = 22.97`, `ExitRates = 1.45%`, `ProductRelated = 29`.
- **Zero-PageValue Buyers (`PageValues == 0`):** Buyer median `ProductRelated_Duration = 875s` (`ExitRates = 2.30%`) vs Non-buyer median `425s` (`ExitRates = 3.01%`).

**G. Unsupervised K-Means Visitor Archetypes (`k = 3`, silhouette = `0.328`):**
- **Cluster 0 (Deep Researchers):** `4,422` sessions (`36.2%`) → **`33.38%` conversion** | medians: `PageValues=3.2`, `ProdPages=42`, `Duration=1579s`, `Exit=1.7%`, `Bounce=0.3%`
- **Cluster 1 (Casual Window Shoppers):** `6,973` sessions (`57.1%`) → **`6.14%` conversion** | medians: `PageValues=0.0`, `ProdPages=12`, `Duration=359s`, `Exit=3.2%`, `Bounce=0.0%`
- **Cluster 2 (Quick Bouncers):** `810` sessions (`6.6%`) → **`0.49%` conversion** | medians: `PageValues=0.0`, `ProdPages=1`, `Duration=0s`, `Exit=20.0%`, `Bounce=20.0%`

---
## 2. Customer Propensity to Purchase (`customer_propensity_train.csv`)
- **Labeled training sessions:** `455,401` | **Unlabeled competition scoring file (`customer_propensity_test.csv`):** `151,655` (excluded from lift stats because test `ordered` column is zero-padded)
- **Missing values:** `0` | **Overall Purchase Rate (`ordered = 1`):** `4.19%` (`19,093` buyers)

### Action-Level Conversion Lift (455,401 Real Sessions)
- `checked_delivery_detail` (`28,633` / `6.3%` sessions): **`65.99%`** buy rate when `1` vs `0.05%` when `0` (`1429.6x`)
- `saw_checkout` (`36,471` / `8.0%` sessions): **`52.35%`** buy rate when `1` vs `0.00%` when `0` (`near-exclusive`)
- `sign_in` (`40,444` / `8.9%` sessions): **`46.92%`** buy rate when `1` vs `0.03%` when `0` (`1664.1x`)
- `basket_icon_click` (`45,153` / `9.9%` sessions): **`30.07%`** buy rate when `1` vs `1.34%` when `0` (`22.4x`)
- `basket_add_detail` (`51,422` / `11.3%` sessions): **`27.47%`** buy rate when `1` vs `1.23%` when `0` (`22.3x`)
- `closed_minibasket_click` (`7,868` / `1.7%` sessions): **`25.36%`** buy rate when `1` vs `3.82%` when `0` (`6.6x`)
- `basket_add_list` (`33,937` / `7.5%` sessions): **`24.51%`** buy rate when `1` vs `2.56%` when `0` (`9.6x`)
- `account_page_click` (`1,626` / `0.4%` sessions): **`23.37%`** buy rate when `1` vs `4.12%` when `0` (`5.7x`)
- `saw_account_upgrade` (`499` / `0.1%` sessions): **`19.84%`** buy rate when `1` vs `4.18%` when `0` (`4.8x`)
- `checked_returns_detail` (`4,180` / `0.9%` sessions): **`16.58%`** buy rate when `1` vs `4.08%` when `0` (`4.1x`)
- `promo_banner_click` (`7,381` / `1.6%` sessions): **`13.02%`** buy rate when `1` vs `4.05%` when `0` (`3.2x`)
- `image_picker` (`12,175` / `2.7%` sessions): **`12.84%`** buy rate when `1` vs `3.96%` when `0` (`3.2x`)
- `saw_delivery` (`2,524` / `0.6%` sessions): **`12.64%`** buy rate when `1` vs `4.15%` when `0` (`3.0x`)
- `detail_wishlist_add` (`1,599` / `0.4%` sessions): **`12.13%`** buy rate when `1` vs `4.16%` when `0` (`2.9x`)
- `saw_sizecharts` (`177` / `0.0%` sessions): **`11.86%`** buy rate when `1` vs `4.19%` when `0` (`2.8x`)
- `list_size_dropdown` (`104,907` / `23.0%` sessions): **`9.87%`** buy rate when `1` vs `2.49%` when `0` (`4.0x`)
- `sort_by` (`16,781` / `3.7%` sessions): **`9.79%`** buy rate when `1` vs `3.98%` when `0` (`2.5x`)
- `saw_homepage` (`132,077` / `29.0%` sessions): **`9.14%`** buy rate when `1` vs `2.17%` when `0` (`4.2x`)
- `device_computer` (`88,448` / `19.4%` sessions): **`6.20%`** buy rate when `1` vs `3.71%` when `0` (`1.7x`)
- `returning_user` (`243,601` / `53.5%` sessions): **`5.32%`** buy rate when `1` vs `2.90%` when `0` (`1.8x`)
- `device_tablet` (`58,457` / `12.8%` sessions): **`5.08%`** buy rate when `1` vs `4.06%` when `0` (`1.2x`)
- `loc_uk` (`424,991` / `93.3%` sessions): **`4.36%`** buy rate when `1` vs `1.82%` when `0` (`2.4x`)
- `device_mobile` (`309,994` / `68.1%` sessions): **`3.60%`** buy rate when `1` vs `5.45%` when `0` (`0.7x`)

---
## 3. UCI Clickstream Data for Online Shopping (`datasets/e-shop clothing 2008.csv`)
- **Total click events:** `165,474` across **`24,026` unique sessions** | **Missing values:** `0`
- **Session depth (clicks per session):** median = `4`, mean = `6.89`, 95th pct = `23`, max = `195`
- **Single-click bounce sessions (`clicks == 1`):** `5,042` (`21.0%` of sessions)
- **Deep multi-category shoppers (`unique_categories >= 3`):** `6,012` (`25.0%` of sessions)
- **Category click distribution:** `Trousers`: `49,742` (30.1%), `Sale`: `38,747` (23.4%), `Blouses`: `38,577` (23.3%), `Skirts`: `38,408` (23.2%)
- **Above-average priced product clicks (`price 2 = 1`):** `51.2%`

---
## 4. Customer Shopping Behavior (`datasets/customer_shopping_behavior.csv`)
- **Total customer purchase records:** `3,900` | **Missing values:** `37` (`Review Rating` nulls: `37`)
- **Average Spend:** `$59.76` (range `$20`–`$100`)
- `Subscription = No`: `2,847` customers, avg spend `$59.87`
- `Subscription = Yes`: `1,053` customers, avg spend `$59.49`
- `Discount Applied = No`: `2,223` customers, avg spend `$60.13`
- `Discount Applied = Yes`: `1,677` customers, avg spend `$59.28`
- **Top Spend Cadence:** `Bi-Weekly` ($60.69, n=547), `Annually` ($60.17, n=572), `Every 3 Months` ($60.08, n=584)