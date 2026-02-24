# 🚖 Dynamic Pricing Strategy & Decision Making System

A comprehensive machine learning pipeline for predicting ride-hailing fares in real-time, built with best practices including **no data leakage**, **cross-validation**, **hyperparameter tuning**, and **residual analysis**.

---

## 📋 Table of Contents

- [Project Overview](#project-overview)
- [Business Problem](#business-problem)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Methodology](#methodology)
- [Feature Engineering](#feature-engineering)
- [Models & Results](#models--results)
- [Key Findings](#key-findings)
- [Technical Highlights](#technical-highlights)
- [Installation & Usage](#installation--usage)
- [Technologies Used](#technologies-used)
- [Future Improvements](#future-improvements)
- [License](#license)

---

## 🎯 Project Overview

This project develops a **data-driven pricing engine** that optimizes ride fares based on supply-demand dynamics, customer behavior, and trip characteristics. The end-to-end ML pipeline covers everything from exploratory analysis to hyperparameter-tuned model evaluation with proper statistical rigor.

---

## 💼 Business Problem

> How can a ride-sharing company optimize prices in real-time to balance supply and demand while maximizing revenue?

Dynamic pricing is critical for ride-hailing platforms to:

- **Manage supply-demand imbalances** by incentivizing drivers during peak periods
- **Retain customers** with fair, transparent pricing
- **Maximize revenue** through data-driven fare optimization

---

## 📊 Dataset

**Source:** [Kaggle — Dynamic Pricing Dataset](https://www.kaggle.com/datasets/arashnic/dynamic-pricing-dataset)

| Feature | Description | Type |
|---|---|---|
| `Number_of_Riders` | Total ride requests (demand) | Numerical |
| `Number_of_Drivers` | Available drivers (supply) | Numerical |
| `Location_Category` | Urban / Suburban / Rural | Categorical |
| `Customer_Loyalty_Status` | Silver / Regular | Categorical |
| `Number_of_Past_Rides` | Customer's ride history | Numerical |
| `Average_Ratings` | Customer's average rating | Numerical |
| `Time_of_Booking` | Night / Evening / Afternoon / Morning | Categorical |
| `Vehicle_Type` | Premium / Economy | Categorical |
| `Expected_Ride_Duration` | Predicted trip duration (min) | Numerical |
| **`Historical_Cost_of_Ride`** | **Ride fare — TARGET variable** | **Numerical** |

---

## 📁 Project Structure

```
dynamic-pricing-ml/
│
├── ride-hailing-prediction.ipynb   # Main notebook (end-to-end pipeline)
├── README.md                       # Project documentation
└── dynamic_pricing.csv             # Dataset
```

---

## 🔬 Methodology

The project follows a structured 13-step approach:

```
1. Data Loading & Inspection
2. Missing Data Analysis
3. Exploratory Data Analysis (EDA)
   ├── 3a. Numerical Feature Distributions
   ├── 3b. Categorical Feature Distributions
   ├── 3c. Target Variable Deep Dive (skewness, kurtosis, outliers)
   ├── 3d. Feature Correlations (heatmap)
   ├── 3e. Categorical Features vs Target
   ├── 3f. Supply-Demand Relationship
   └── 3g. Multi-Dimensional Analysis
4. Feature Engineering
5. Data Preprocessing (encoding, scaling — NO data leakage)
6. Train-Test Split (80/20) + StandardScaler
7. Model Training (5 models × 5-Fold CV)
8. Test Set Evaluation
9. Comprehensive Model Comparison
10. Hyperparameter Optimization (RandomizedSearchCV)
11. Feature Importance Analysis
12. Residual Analysis
13. Conclusion
```

---

## ⚙️ Feature Engineering

Three domain-driven features were created:

| Feature | Formula | Rationale |
|---|---|---|
| `Demand_Supply_Ratio` | `Riders / Drivers` | Core surge pricing indicator |
| `Supply_Gap` | `Riders - Drivers` | Absolute demand excess |
| `Customer_Value_Index` | `Ratings × Past_Rides` | Composite customer loyalty metric |

---

## 🏆 Models & Results

### Cross-Validation Results (5-Fold)

| Model | CV Mean R² | CV Mean RMSE | CV Mean MAE |
|---|---|---|---|
| Linear Regression | Baseline | — | — |
| Decision Tree | — | — | — |
| Random Forest | — | — | — |
| Gradient Boosting | — | — | — |
| XGBoost | — | — | — |

> *Note: Exact values are generated when you run the notebook.*

### Hyperparameter Tuning

Top 2 models were tuned using **RandomizedSearchCV**:

- **Random Forest**: Tuned `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`
- **XGBoost**: Tuned `n_estimators`, `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`, `min_child_weight`

---

## 🔑 Key Findings

1. **Demand-Supply Ratio** and **Expected Ride Duration** are the strongest price predictors
2. **Premium vehicles** command significantly higher fares than Economy
3. **Urban locations** exhibit different pricing dynamics compared to Rural/Suburban
4. **Tree-based ensemble models** (Random Forest, XGBoost, Gradient Boosting) significantly outperform Linear Regression
5. Residual analysis confirms the model produces **unbiased predictions** with no systematic error patterns

---

## ✅ Technical Highlights

| Aspect | Implementation |
|---|---|
| **Data Leakage Prevention** | StandardScaler fit only on training data |
| **Encoding** | One-Hot Encoding with `drop_first=True`; `astype(int)` only on dummy columns |
| **Validation Strategy** | 5-Fold Cross-Validation + held-out test set |
| **Hyperparameter Tuning** | RandomizedSearchCV with parallel execution |
| **Model Interpretability** | Feature importance from tree-based models |
| **Error Diagnostics** | Full residual analysis (distribution, homoscedasticity, independence) |

---

## 🚀 Installation & Usage

### Prerequisites

```bash
Python >= 3.9
```

### Install Dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost
```

### Run

1. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/arashnic/dynamic-pricing-dataset)
2. Open `ride-hailing-prediction.ipynb` in Jupyter Notebook / Kaggle / Google Colab
3. Update the data path if needed:
   ```python
   df = pd.read_csv('your/path/to/dynamic_pricing.csv')
   ```
4. Run all cells

---

## 🛠️ Technologies Used

- **Python 3.9+**
- **pandas** — Data manipulation
- **NumPy** — Numerical computing
- **Matplotlib & Seaborn** — Visualization
- **scikit-learn** — ML models, preprocessing, evaluation
- **XGBoost** — Gradient boosting framework

---

## 🔮 Future Improvements

- [ ] Deploy the model as a REST API (Flask / FastAPI)
- [ ] Add SHAP values for deeper model interpretability
- [ ] Implement time-series based dynamic pricing with temporal features
- [ ] Build a real-time pricing dashboard (Streamlit / Gradio)
- [ ] Add containerization with Docker
- [ ] A/B testing framework for pricing strategies

---

## 📄 License

This project is for educational purposes. Dataset sourced from [Kaggle](https://www.kaggle.com/datasets/arashnic/dynamic-pricing-dataset).
