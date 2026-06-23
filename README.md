# 🩺 Childhood Diabetes Risk Prediction Using Machine Learning

> A comparative machine learning study for predicting diabetes type in children and adolescents (aged 0–18).

---

## 📌 Project Overview

This project investigates the risk of diabetes in the **under-18 population** using five different machine learning classification algorithms. The dataset is filtered to include only pediatric patients (≤ 18 years old), and each patient's **developmental stage** (Infancy, Early Childhood, Middle Childhood, Adolescence) is used as an additional feature.

The models are evaluated and compared using accuracy, classification metrics (precision, recall, F1-score), regression error metrics (RMSE, MAE, MSE, NRMSE, R²), and non-parametric statistical tests (Wilcoxon signed-rank test).

---

## 🎯 Objectives

- Predict the **type of diabetes** (e.g., Type 1, Type 2, MODY, etc.) in children aged 0–18
- Compare the performance of 5 machine learning models on pediatric data
- Identify the **top 10 most important features** for each model
- Statistically validate model performance differences using the **Wilcoxon Signed-Rank Test**
- Analyze feature correlations with **heatmap visualizations**
- Perform **Chi-Square tests** to assess the association between categorical features and the target class

---

## 📁 Project Structure

```
gpprojectnew/
│
├── diabetes_dataset00.csv              # Main dataset (semicolon-delimited)
│
├── logistic.py                         # Logistic Regression model
├── randomforest.py                     # Random Forest model
├── svm.py                              # Support Vector Machine (SVM) model
├── mlp.py                              # Multi-Layer Perceptron (Neural Network) model
├── xgboosting.py                       # XGBoost model
│
├── wilcoxon_test.py                    # Pairwise Wilcoxon signed-rank test across all models
├── stats_tests.py                      # Chi-Square independence test utility
├── metrics_utils.py                    # Regression metrics (RMSE, MAE, MSE, NRMSE, R²)
│
├── wilcoxon_pairwise_results.csv       # Output: pairwise Wilcoxon test results
│
├── feature_importance_top10_under18.png
├── logistic_feature_importance_top10_18under_.png
├── mlp_top10_features.png
├── svm_permutation_importance_top10_under18.png
├── xg_feature_importance_top10_under18.png
│
├── top10_correlation_matrix_logistic.png
├── top10_correlation_matrix_mlp.png
├── top10_correlation_matrix_randomforest.png
├── top10_correlation_matrix_svm.png
├── top10_correlation_matrix_xgboost.png
│
├── requirements.txt
└── README.md
```

---

## 🤖 Machine Learning Models

| Model | Script | Feature Importance Method |
|---|---|---|
| Logistic Regression | `logistic.py` | Coefficient magnitudes (max abs coef) |
| Random Forest | `randomforest.py` | Built-in `feature_importances_` |
| Support Vector Machine | `svm.py` | Permutation Importance |
| MLP Neural Network | `mlp.py` | Input-layer weight magnitudes |
| XGBoost | `xgboosting.py` | Built-in `feature_importances_` |

All models:
- Filter the full dataset to **Age ≤ 18**
- Add a **Developmental Period** feature (Infancy / Early Childhood / Middle Childhood / Adolescence)
- Apply **one-hot encoding** for categorical variables
- Use **80/20 train-test split** with `random_state=42`
- Apply **StandardScaler** (where applicable)
- Output **Top 10 feature importance** plots and **Pearson correlation heatmaps**
- Perform a **new patient prediction** with example data
- Run **Chi-Square tests** for all categorical features vs. target

---

## 📊 Dataset

**File:** `diabetes_dataset00.csv` (semicolon `;` separated)

The dataset includes a wide range of clinical, genetic, lifestyle, and demographic features:

| Category | Features |
|---|---|
| **Genetic / Biological** | Genetic Markers, Autoantibodies, Genetic Testing, Pancreatic Health |
| **Clinical Measurements** | Insulin Levels, BMI, Blood Pressure, Cholesterol Levels, Blood Glucose Levels, Waist Circumference |
| **Lifestyle** | Physical Activity, Dietary Habits, Smoking Status, Alcohol Consumption |
| **Medical History** | Family History, History of PCOS, Cystic Fibrosis Diagnosis, Steroid Use History, Previous Gestational Diabetes |
| **Diagnostic Tests** | Glucose Tolerance Test, Liver Function Tests, Urine Test, Pulmonary Function |
| **Demographics** | Age, Ethnicity, Socioeconomic Factors, Birth Weight |
| **Derived Feature** | Developmental Period (Infancy / Early Childhood / Middle Childhood / Adolescence) |

**Target variable:** `Target` — The **type of diabetes** (multi-class classification)

**📦 Dataset Source:**  
The dataset used in this project is publicly available on Kaggle:  
🔗 [Diabetes Dataset by Ankit Batra — Kaggle](https://www.kaggle.com/datasets/ankitbatra1210/diabetes-dataset/data)

---

## 📈 Evaluation Metrics

Each model is evaluated with:

- **Accuracy**
- **Classification Report** (Precision, Recall, F1-Score per class)
- **RMSE** — Root Mean Squared Error
- **MAE** — Mean Absolute Error
- **MSE** — Mean Squared Error
- **NRMSE** — Normalized RMSE
- **R²** — Coefficient of Determination

---

## 🔬 Statistical Testing

### Chi-Square Test (`stats_tests.py`)
Tests whether each **categorical feature** is statistically independent from the **Target** (diabetes type).
- Returns: χ² statistic, p-value, degrees of freedom, minimum expected count

### Wilcoxon Signed-Rank Test (`wilcoxon_test.py`)
Pairwise comparison of all 5 models using **10-Fold Stratified Cross-Validation F1-macro scores**.
- Includes: Shapiro-Wilk normality check, Wilcoxon W statistic & p-value, Bootstrap 95% Confidence Interval for mean F1 difference
- Results exported to: `wilcoxon_pairwise_results.csv`

---

## 🚀 How to Run

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run a model
```bash
python logistic.py
python randomforest.py
python svm.py
python mlp.py
python xgboosting.py
```

### 4. Run statistical comparison
```bash
python wilcoxon_test.py
```

> ⚠️ Make sure `diabetes_dataset00.csv` is present in the same directory as the scripts.

---

## 🖼️ Sample Visualizations

The following plots are generated automatically when running the scripts:

- **Feature importance bar charts** (top 10 features per model)
- **Pearson correlation heatmaps** (top 10 features per model)

---

## 🧪 Example New Patient Prediction

Each model script includes a hardcoded example of a **10-year-old patient** with specific clinical values. Running any script will output:

- Predicted diabetes type
- Probability for each diabetes class (sorted highest to lowest)

---

## 🛠️ Requirements

- Python 3.8+
- pandas
- numpy
- scikit-learn
- xgboost
- matplotlib
- seaborn
- scipy

Install all with:
```bash
pip install -r requirements.txt
```

---

## 👤 Author

**Aysenur Sariot**  
Computer Engineering Student  

---

## 📄 License

This project is for academic/research purposes.
