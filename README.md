# Regional Replenishment & Shortage-Risk Cockpit
 [![Live Demo](https://img.shields.io/badge/Streamlit-Live%20Demo-brightgreen)](https://6g2msuwhvpzmwcpmdedvef.streamlit.app/)

---

* Gulf & Levant supply planning and shortage-risk decision-support repository for Professional Makeup (`800` SKUs across `6` Gulf and Levant markets: `DXB_UAE`, `RUH_KSA`, `KWI_KWT`, `DOH_QAT`, `BEY_LBN`, and `AMM_JOR`, totaling `4,800` SKU-market pairs).

* Combines 156-week historical demand/fulfillment modeling, exponential smoothing backtesting, ABC-segmented safety stock benchmarking, 4-to-8 week stock roll-forward projections, a Streamlit control tower, and automated Markdown Weekly Planner Briefs.

## Problem
---

* Regional replenishment teams face fragmented visibility into incoming PO delays, seasonal demand spikes (Ramadan & Eid, Back-to-School, White Friday), and hero-shade stockout exposure across Gulf and Levant distribution nodes.

* Flat safety stock buffers under-protect high-velocity Class A lip, eye, and face shades (such as `NYX-0721` and `NYX-0359`) on longer Levant lead lanes while over-allocating working capital elsewhere.

* In the unmitigated 8-week baseline (`Weeks 157–164`), `4,794` of `4,800` SKU-market pairs (`99.9%`) project zero-stock events with `AED 122,455,845.07` in lost-sales exposure and `1,998,586` recommended order units (`AED 40,540,626.33` COGS).

## Solution
---

* **Data & QA (`src/data_generator.py`, Notebook 01):** Generates `800` SKUs, `748,800` weekly demand/fulfillment rows, `4,800` inventory snapshots, and `8,898` multi-wave open POs with distressed, tight, and healthy replenishment regimes.

* **Forecasting (`src/forecasting.py`, Notebook 02):** Benchmarks Moving Average (`4W`), Exponential Smoothing (`alpha=0.3`, best `0.2837` overall WMAPE), and Seasonal Naive (`52W`, lowest `-0.0585` bias).
                                                                                                                                                                               
* **Segmented Policy (`src/inventory_policy.py`, Notebook 03):** Replaces flat 14-day buffers (`AED 18.63M`) with ABC-tiered safety stock incorporating demand and lead-time variance (`AED 21.46M` across `1,053,625` units).

* **Shortage Engine & Briefs (`src/projection_engine.py`, `src/brief_generator.py`, Notebook 04):** Projects 4-to-8 week inventory trajectories, ranks risks by lost-sales revenue in AED, assigns S&OE actions, and writes `docs/weekly_planner_brief.md`.

* **Interactive Cockpit (`app/streamlit_app.py`, `app/components/`):** Provides scope filters, KPI cards, ranked shortage-risk triage tables, Plotly trajectory charts, schema-resilient forecast accuracy views, what-if levers, CSV order exports, and live brief generation.

## Tech Stack
---

* **Languages & Data:** Python, SQL, Parquet, YAML, Markdown
* **Analytics & Modeling:** pandas, NumPy, PyYAML, PyArrow
* **Visualization & App:** Streamlit, Plotly, Jupyter Notebooks
* **Testing & Tooling:** pytest, Windows Command Prompt (`cmd`), Git

## Recommendations
---

* **Default to the 4-Week Freeze Window for Daily Triage:** Use `horizon_weeks=4` (`1,925` stockout-risk pairs, `2,032` below safety stock, `843` healthy, `AED 22.90M` exposure) for immediate PO pull-forwards and air-freight splits, while retaining 8-week runs for upstream plant slot reservations.

* **Protect Top-Concentration Hero Shades First:** Re-score and expedite `NYX-0721` (`Can't Stop Won't Stop` - `F244-ALA`, `AED 36.75M` across top-10 rows) and `NYX-0359` (`Ultimate Shadow` - `E122-CHA`) via Dubai hub reallocation before releasing C-tier purchase orders.

* **Recalibrate Wave-2/3 PO Cadence & Bias Controls:** Add a week-8 replenishment wave in synthetic/planning baselines to prevent end-of-horizon cliff effects, and review the `-0.1365` exponential smoothing under-forecast bias ahead of White Friday and Ramadan promotions.

---
## Developed by Aklilu Abera | Supply Planner | Supply Chain Data Analyst*
