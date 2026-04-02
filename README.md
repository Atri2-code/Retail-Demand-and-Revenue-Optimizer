# 🛒 Retail Demand & Revenue Optimizer

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-1E2022?style=for-the-badge&logo=xgboost&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)

An interactive supply chain forecasting tool designed for FMCG/Retail clients. This project bridges the gap between machine learning metrics and business value by allowing category managers to simulate promotional "What-If" scenarios and visualize their impact on inventory risk and predicted revenue.

## 📊 Business Impact
* **Inventory Optimization:** Flags high-risk stock-out periods based on non-linear holiday and promotional trends.
* **Revenue Simulation:** Translates XGBoost demand predictions into projected financial lift based on discount elasticity.

## ⚙️ Architecture & Pipeline
1. **Data Ingestion:** Automated fetching of historical retail data.
2. **Feature Engineering:** Extracts seasonality, promotional depth, and day-of-week matrices.
3. **Inference Engine:** XGBoost regressor optimized for time-series retail spikes.
4. **Client Interface:** Streamlit dashboard for non-technical stakeholder interaction.

## 🚀 Quick Start
```bash
git clone [https://github.com/Atri2-code/retail-demand-optimizer.git](https://github.com/Atri2-code/retail-demand-optimizer.git)
cd retail-demand-optimizer
pip install -r requirements.txt
python model_trainer.py
streamlit run app.py
