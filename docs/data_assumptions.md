# Synthetic Dataset Assumptions — NYX Regional Replenishment Cockpit

## 1. Scope & Granularity
- **Catalog Size:** 800 active color cosmetics SKUs across three core NYX categories: **Lip (42%)**, **Eye (30%)**, and **Face (28%)**, with realistic shade proliferation per product family.
- **Regional Network:** 6 markets supplied via the Dubai regional hub (`DXB_UAE`, `RUH_KSA`, `KWI_KWT`, `DOH_QAT`, `BEY_LBN`, `AMM_JOR`).
- **Time Horizon:** 156 historical weeks (3 years) + 8-week forward replenishment projection window (`4,800` SKU-market planning combinations; `748,800` historical weekly records).

## 2. Demand Mechanics
- **Shade Skew (Pareto Distribution):** Within each product line, hero universal shades follow a log-normal/Pareto volume distribution where the top 20% of shades drive 75–80% of unit demand, while niche shades exhibit low, intermittent velocity.
- **Regional Seasonality:**
  - **Ramadan & Eid Peak (Weeks 10–15):** +45% regional demand uplift across Lip, Eye, and Face categories.
  - **Back-to-School (Weeks 34–36):** +20% uplift concentrated in everyday Lip and Eye essentials.
  - **White Friday (Weeks 47–48):** +65% promotional surge across GCC and Levant e-commerce and retail partners.
- **Promotional & Viral Spikes:** Random 1–2 week social/influencer spikes (`1.35x` to `2.40x` baseline demand) occur at an 8% weekly probability per product line.
- **New Product Introductions (NPI):** 10% of SKUs represent recent launches exhibiting an initial 6-week pipeline-fill ramp followed by stabilization.

## 3. Supply Lead Times & Disruptions
- **Base Lead Times:** Range from `3.0 weeks` (UAE Dubai Hub) to `5.5 weeks` (Levant cross-border transit), with market-specific lead-time standard deviations (`0.6` to `1.4` weeks).
- **Disruptions:** Random port, customs, or upstream plant delays occur on 3% of replenishment cycles, extending effective lead time by `1.75x` and creating realistic OTIF misses and projected stockout risks.