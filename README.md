# 🏥 Exploratory Data Analysis — Obesity Levels & Lifestyle Habits

> **Ynov Project** — Louey Barbirou · February 2026

## 📋 Overview

This project presents a comprehensive **Exploratory Data Analysis (EDA)** on the relationship between lifestyle habits and obesity levels. Using a dataset of 2,111 individuals from Mexico, Peru, and Colombia, we investigate how factors such as diet, physical activity, and transportation habits correlate with different weight categories.

## 📊 Dataset

| Info | Details |
|---|---|
| **Source** | [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/544/estimation+of+obesity+levels+based+on+eating+habits+and+physical+condition) |
| **Samples** | 2,111 individuals |
| **Features** | 16 attributes (demographic, dietary, physical activity) |
| **Target** | `NObeyesdad` — 7 obesity levels (Insufficient Weight → Obesity Type III) |

### Key Variables

- **Demographics** — Age, Gender, Height, Weight
- **Diet** — Vegetable intake (FCVC), Meals/day (NCP), Caloric food (FAVC), Snacking (CAEC), Alcohol (CALC), Water intake (CH2O)
- **Activity** — Physical activity frequency (FAF), Screen time (TUE), Transportation (MTRANS)
- **Medical** — Family history of overweight, Technology use (SCC)

## 🔍 Analysis Highlights

- **BMI Computation** — Derived BMI to complement the existing features
- **Outlier Detection** — IQR-based identification across key numeric variables
- **Univariate Analysis** — Distribution study of all numeric and categorical features
- **Bivariate & Multivariate** — Correlation matrix, cross-tabulations, and stratified visualizations
- **Statistical Testing** — Chi², Kruskal-Wallis, and Cramér's V for association significance
- **Predictive Modeling** — Random Forest, Logistic Regression, and XGBoost comparison with optimized hyperparameters

## 🛠️ Tech Stack

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.x-150458?logo=pandas)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.x-F7931E?logo=scikit-learn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.x-11557C)
![Seaborn](https://img.shields.io/badge/Seaborn-0.13-4C72B0)
![XGBoost](https://img.shields.io/badge/XGBoost-2.x-FF6600)

## 📁 Project Structure

```
├── EDA_Obesity.ipynb              # Main Jupyter notebook (full analysis)
├── ObesityDataSet_raw_and_data_sinthetic.csv  # Raw dataset
├── build_notebook.py              # Script to generate the notebook programmatically
├── donnees_encodees.csv           # Pre-encoded dataset for modeling
├── .gitignore
└── README.md
```

## 🚀 Getting Started

```bash
# Clone the repository
git clone https://github.com/lucabarb/Data-Analysis-Obesity-Levels-Lifestyle-Habits.git
cd Data-Analysis-Obesity-Levels-Lifestyle-Habits

# Create a virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
.venv\Scripts\activate     # Windows

# Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn xgboost jupyter

# Launch the notebook
jupyter notebook EDA_Obesity.ipynb
```

## 📈 Key Results

| Model | Accuracy | Macro F1 |
|---|---|---|
| Random Forest | ~95% | ~0.95 |
| XGBoost | ~94% | ~0.94 |
| Logistic Regression | ~85% | ~0.84 |

> Random Forest achieves the best overall performance with excellent generalization across all 7 obesity classes.

## 📝 License

This project was developed as part of the **Ynov** curriculum. For academic use only.

---

<p align="center">
  Made with ❤️ by <a href="https://github.com/lucabarb">Louey Barbirou</a>
</p>
