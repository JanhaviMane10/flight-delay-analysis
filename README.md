# ✈️ Statistical Analysis of Flight Delay Predictors
### A Nested Regression Approach using 2024 BTS Data

[![Python](https://img.shields.io/badge/Python-3.x-blue)](https://python.org)
[![statsmodels](https://img.shields.io/badge/statsmodels-OLS%20Regression-green)](https://www.statsmodels.org)
[![Data](https://img.shields.io/badge/Data-BTS%202024-orange)](https://www.transtats.bts.gov/)

---

## 📋 Project Overview

Flight delays cost the U.S. aviation system billions of dollars annually. This project analyzes **15,046 carrier–airport observations** from the Bureau of Transportation Statistics (BTS) 2024 dataset to identify which operational, environmental, and system-level factors most strongly predict average arrival delay time.

**Key Question:** *Which factors actually cause flight delays — and by how much?*

---

## 🔍 Key Findings

| Predictor | Standardized β | Significance |
|---|---|---|
| Carrier Delay Rate | 0.3949 | p < 0.001 ✅ |
| Late Aircraft Rate | 0.3650 | p < 0.001 ✅ |
| Weather Delay Rate | 0.1960 | p < 0.001 ✅ |
| NAS Delay Rate | 0.1383 | p < 0.001 ✅ |
| Cancellation Rate | 0.0587 | p < 0.001 ✅ |
| Flight Volume (log) | -0.0061 | p = 0.612 ❌ |
| Month (Seasonality) | -0.0031 | p = 0.658 ❌ |

**Surprise finding:** Flight volume and seasonality are NOT significant predictors once operational delay rates are controlled for. A busy airport is not necessarily a delayed airport.

---

## 📊 Model Performance

| Model | Adj. R² | RMSE | Key Variables |
|---|---|---|---|
| M1: Baseline | 0.0013 | 15.76 min | Log flight volume only |
| M2: + Delay Rates | 0.4313 | 11.89 min | + All delay cause rates |
| M3: + Seasonality | 0.4313 | 11.89 min | + Month (not significant) |

**Nested F-test (M1 → M2):** F = 1,626.23, p < 1×10⁻¹⁶  
Adding delay cause rates provides massive improvement over baseline.

---

## 🗂️ Dataset

- **Source:** [BTS Airline On-Time Performance & Delay Causes (2024)](https://www.transtats.bts.gov/)
- **Size:** 15,046 observations (after cleaning)
- **Coverage:** 356 U.S. airports, 21 commercial carriers, 12 months
- **Key variables:** Carrier delay rate, weather delay rate, NAS delay rate, late aircraft rate, cancellation rate, diversion rate, log flight volume, month

---

## 🛠️ Methods

- **Data Cleaning:** Removed 14 incomplete rows, engineered delay rates per 1,000 flights, log-transformed flight volume
- **Nested Regression:** Built 4 nested OLS models (M1–M4) using `statsmodels`
- **Hypothesis Testing:** Global F-tests, nested F-tests, individual t-tests with HC3 robust standard errors
- **Diagnostics:** Breusch-Pagan test (heteroscedasticity), Durbin-Watson (autocorrelation), VIF (multicollinearity), Cook's distance (influential observations)
- **Outlier Treatment:** Retained 529 extreme observations (3.51%) as genuine high-impact events

---

## 📁 Repository Structure

```
flight-delay-analysis/
├── final_analysis.py          ← Main analysis script
├── data/
│   └── bts_delay_2024.csv    ← Raw BTS dataset
├── outputs/
│   ├── carrier_delay_rankings.csv
│   ├── airport_delay_rankings.csv
│   └── figures/               ← All charts and diagnostic plots
├── final_report_DSE.pdf       ← Full academic report
├── DSE_Project_ppt.pptx       ← Presentation slides
└── README.md
```

---

## 🚀 How to Run

```bash
# Clone the repo
git clone https://github.com/JanhaviMane10/flight-delay-analysis.git
cd flight-delay-analysis

# Install dependencies
pip install pandas numpy statsmodels scipy matplotlib seaborn scikit-learn

# Run the analysis
python final_analysis.py
```

---

## 📈 Visualizations

The analysis produces:
- Correlation matrix heatmap
- EDA plots (delay distributions, flight volume, monthly trends)
- Regression coefficient plot with 95% CIs
- Standardized effect size chart
- Model diagnostic plots (Q-Q, residuals vs fitted, Cook's distance)
- Carrier and airport delay rankings

---

## 💡 Business Implications

**For Airlines:** Carrier and late-aircraft delays are the most controllable factors. Improving turnaround efficiency and crew scheduling could significantly reduce average delays.

**For Policymakers:** NAS investment (NextGen ATC systems) would address the 3rd largest predictor of delays.

**For Travelers:** Choose carriers with low operational delay rates, avoid tight connections, and book early morning flights.

---

## 👥 Team

**Group 13 — Arizona State University, MS Data Science**
- Janhavi Shrinivas Mane
- Nikhil Mandke
- Venkata Srirama Phaninatha Mallela
- Dhathri Reddy Madhusudhana Reddy

*This project was completed as part of the DSE coursework at ASU.*

---

## 🔧 Technologies

`Python` `pandas` `numpy` `statsmodels` `scipy` `matplotlib` `seaborn` `scikit-learn`
