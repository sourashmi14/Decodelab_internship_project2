# 📊 HR Employee Attrition — Exploratory Data Analysis
### DecodeLabs | Data Analytics Internship | Project 2 | Batch 2026

---

## 🎯 Problem Statement
The HR department suspects high employee attrition is costing the company
₹2–5 Lakhs per lost employee in rehiring costs. This EDA investigates:
**WHO is leaving, WHY they leave, and WHAT patterns predict attrition.**

---

## 📁 Project Structure

```
hr_eda_project/
├── generate_dataset.py        ← Generates synthetic HR dataset (500 rows)
├── hr_eda_analysis.py         ← Full EDA script (8 sections)
├── hr_employee_data.csv       ← Dataset (auto-generated)
├── fig1_distributions.png    ← Distribution charts for all numeric features
├── fig2_attrition_analysis.png ← Attrition deep-dive (6 charts)
├── fig3_outliers.png          ← IQR boxplot outlier fingerprints
├── fig4_correlation_heatmap.png ← Pearson correlation heatmap
└── README.md                  ← This file
```

---

## ▶️ How to Run

**Step 1 — Install dependencies**
```bash
pip install pandas numpy matplotlib
```

**Step 2 — Generate dataset**
```bash
python generate_dataset.py
```

**Step 3 — Run full EDA**
```bash
python hr_eda_analysis.py
```

All 4 chart images will be saved in the same folder.

---

## 🔍 EDA Sections

| Section | Description |
|---------|-------------|
| 1 | Data loading & first look — shape, dtypes, preview |
| 2 | Data quality audit — missing values, duplicates, fixes |
| 3 | Descriptive statistics — mean, median, std, skewness |
| 4 | Outlier detection — IQR method, fence calculations |
| 5 | Attrition analysis — by dept, level, satisfaction, gender |
| 6 | Correlation analysis — Pearson r vs attrition |
| 7 | Visualization suite — 4 publication-quality figures |
| 8 | Executive summary — findings + recommendations |

---

## 📌 Key Findings

1. **Attrition rate: 36.8%** — 184 employees left, costing ₹6.44 Cr
2. **Satisfaction Score** is the strongest attrition predictor (r = -0.234)
   - Score 1 → 57% attrition | Score 5 → 31% attrition
3. **HR & Engineering** departments have the highest attrition (~42%)
4. **Gender pay gap detected** — Female employees earn ~6.5% less
5. **Salary is right-skewed** → Median (₹7.16L) better than Mean (₹8.42L)

---

## 📋 Skills Demonstrated
- `pandas` — data loading, groupby, aggregation, cleaning
- `numpy` — statistical calculations, IQR, z-score logic
- `matplotlib` — histograms, boxplots, bar charts, heatmaps
- Descriptive statistics, outlier detection, correlation analysis
- Business translation of analytical findings

---

## ⚠️ Important Note
> Correlation ≠ Causation. All findings are investigative CLUEs, not verdicts.
> Confounding variables (city, role type, manager quality) may exist.
> Validate with domain experts before taking HR action.

---
*Built for DecodeLabs Data Analytics Internship — Project 2*
