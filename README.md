# 🛍️ E-Commerce Purchase Intent & Explainable AI (XAI)

An end-to-end Machine Learning & Explainable AI system that predicts real-time visitor purchase propensity across **12,000 e-commerce sessions**, calibrates intervention cutoffs using unit-economics ROI, and explains every prediction with **SHAP** and **LIME**.

---

## 🏗️ System Architecture

```text
dataset/ecommerce_sessions.csv (12,000 rows × 18 cols)
        │
        ▼
[1] Schema Validation & Ingestion (src/data/loader.py)
        │
        ▼
[2] Behavioural Feature Engineering (src/features/engineering.py)
    └── TotalPages, TotalDuration, ProductPageShare, ProductTimeShare,
        AvgTimePerProductPage, BounceToExitRatio, IsReturningVisitor
        │
        ▼
[3] Leakage-Safe Preprocessing (src/preprocessing/pipeline.py)
    └── log1p + RobustScaler (skewed counts/durations) | OneHotEncoder (nominal IDs)
        │
        ▼
[4] 6-Algorithm Stratified CV + MLflow + Profit Threshold Tuner (src/models/)
    └── Logistic Regression, Decision Tree, Random Forest, XGBoost, LightGBM, CatBoost
        │
        ├──► [5A] FastAPI Real-Time Scoring & XAI Service (src/api/app.py)
        └──► [5B] Interactive Streamlit Executive Studio (dashboard/app.py)