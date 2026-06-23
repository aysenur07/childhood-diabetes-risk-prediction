# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
from xgboost import XGBClassifier
import time
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
import seaborn as sns
from metrics_utils import regression_metrics
from stats_tests import chi_square_many


print("--- XGBoost Model (Under 18) ---")


file_name = "diabetes_dataset00.csv"
df_full = pd.read_csv(file_name, sep=';')
df = df_full[df_full['Age'] <= 18].copy()
print(f"Out of a total of {len(df_full)} records, we are working with {len(df)} records that are 18 years and under...")


bins = [-float('inf'), 2, 6, 11, 18]
labels = ['Infancy (0-2)', 'Early Childhood (3-6)', 'Second Childhood (7-11)', 'Adolescence (12-18)']
df['Developmental Period'] = pd.cut(df['Age'], bins=bins, labels=labels, right=True)


Y = df['Target']
X = df.drop('Target', axis=1)
X = pd.get_dummies(X, drop_first=True)
model_columns = X.columns  # Save column names for new patient prediction

le = LabelEncoder()
Y_encoded = le.fit_transform(Y)

X_train, X_test, Y_train, Y_test = train_test_split(X, Y_encoded, test_size=0.2, random_state=42)


print("\n" + "-" * 50)
print("XGBoost Model Training Is Starting...")
print("-" * 50)
start_time = time.time()

xgb_model = XGBClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric='mlogloss',
    random_state=42
)

xgb_model.fit(X_train, Y_train)
Y_pred_xgb = xgb_model.predict(X_test)
xgb_accuracy = accuracy_score(Y_test, Y_pred_xgb)
end_time = time.time()

print(f"XGBoost Training Duration: {end_time - start_time:.2f} seconds")
print(f"Accuracy: {xgb_accuracy:.4f}")
print("\nClassification Report (XGBoost):")
print(classification_report(Y_test, Y_pred_xgb, target_names=le.classes_, zero_division=0))


feature_importances = pd.Series(xgb_model.feature_importances_, index=model_columns)
top_10_features = feature_importances.nlargest(10)
print("\n-------------------------------------------------")
print("Most Effective (Top 10) Features in Prediction (Under 18):")
print(top_10_features)


# ==========================================================
# CORRELATION MATRIX AMONG TOP 10 FEATURES (HEATMAP / MATRIX)
# ==========================================================

top10_cols = list(top_10_features.index)

corr = X_test[top10_cols].corr(method="pearson")

plt.figure(figsize=(10, 8))
sns.heatmap(
    corr,
    annot=True,
    fmt=".2f",
    cmap="Blues",
    square=True,
    cbar=True
)

plt.title("Correlation Matrix of the Top 10 Parameters (XGBoost – Under 18 Population)", fontsize=10)
plt.xlabel("Parameters")
plt.ylabel("Parameters")
plt.tight_layout()
plt.savefig("top10_correlation_matrix_xgboost.png", dpi=300)
plt.show()


plt.figure(figsize=(12, 6))

top_10_features_sorted = top_10_features.sort_values(ascending=True)
top_10_features_sorted.plot(kind='barh')

plt.title('Most Important Features in Diabetes Type Prediction (Under 18)', fontsize=16)
plt.xlabel('Feature Importance (Importance)', fontsize=14)
plt.ylabel('Features', fontsize=14)

for i, (feature, value) in enumerate(top_10_features_sorted.items()):
    plt.text(
        value + 0.001,
        i,
        f"{value:.4f}",
        va='center',
        fontsize=10
    )

plt.tight_layout()
plt.savefig("xg_feature_importance_top10_under18.png")
plt.close()


print("--------------------------------------------------")

rmse_xgb, mae_xgb, mse_xgb, nrmse_xgb, r2 = regression_metrics(Y_test, Y_pred_xgb)

print("Performance Metrics")
print(f"RMSE  : {rmse_xgb:.3f}")
print(f"MAE   : {mae_xgb:.3f}")
print(f"MSE   : {mse_xgb:.3f}")
print(f"NRMSE : {nrmse_xgb:.3f}")
print(f"R²    : {r2:.3f}")



categorical_cols = [
    "Genetic Markers",
    "Autoantibodies",
    "Family History",
    "Environmental Factors",
    "Physical Activity",
    "Dietary Habits",
    "Ethnicity",
    "Socioeconomic Factors",
    "Smoking Status",
    "Alcohol Consumption",
    "Glucose Tolerance Test",
    "History of PCOS",
    "Previous Gestational Diabetes",
    "Pregnancy History",
    "Cystic Fibrosis Diagnosis",
    "Steroid Use History",
    "Genetic Testing",
    "Liver Function Tests",
    "Urine Test",
    "Early Onset Symptoms",
    "Developmental Period",   
]

summary, details = chi_square_many(df, categorical_cols, target="Target")
print("\n--- Chi-Square Results (Feature vs Target) ---")
print(summary.to_string(index=False))
 

print("\nNEW PATIENT PREDICTION (Under 18 Model)")

new_patient_data = {
    'Genetic Markers': 'Positive',
    'Autoantibodies': 'Positive',
    'Family History': 'No',
    'Environmental Factors': 'Present',
    'Insulin Levels': 15,
    'Age': 10,
    'BMI': 17,
    'Physical Activity': 'High',
    'Dietary Habits': 'Unhealthy',
    'Blood Pressure': 95,
    'Cholesterol Levels': 140,
    'Waist Circumference': 30,
    'Blood Glucose Levels': 110,
    'Ethnicity': 'Low Risk',
    'Socioeconomic Factors': 'Medium',
    'Smoking Status': 'Non-Smoker',
    'Alcohol Consumption': 'Low',
    'Glucose Tolerance Test': 'Normal',
    'History of PCOS': 'No',
    'Previous Gestational Diabetes': 'No',
    'Pregnancy History': 'Normal',
    'Weight Gain During Pregnancy': 0,
    'Pancreatic Health': 50,
    'Pulmonary Function': 80,
    'Cystic Fibrosis Diagnosis': 'No',
    'Steroid Use History': 'No',
    'Genetic Testing': 'Positive',
    'Neurological Assessments': 2,
    'Liver Function Tests': 'Normal',
    'Digestive Enzyme Levels': 50,
    'Urine Test': 'Normal',
    'Birth Weight': 3000,
    'Early Onset Symptoms': 'Yes'
}

new_patient_df = pd.DataFrame([new_patient_data])
new_patient_df['Developmental Period'] = pd.cut(
    new_patient_df['Age'], bins=bins, labels=labels, right=True
)
new_patient_df = pd.get_dummies(new_patient_df, drop_first=True)
new_patient_df = new_patient_df.reindex(columns=model_columns, fill_value=0)


prediction = xgb_model.predict(new_patient_df)[0]
prediction_class = le.classes_[prediction]
prediction_probability = xgb_model.predict_proba(new_patient_df)[0]

print(f"\nEstimated Type of Diabetes for the New Patient: {prediction_class}")

probability_df = pd.DataFrame(prediction_probability, index=le.classes_, columns=['Probability (%)'])
probability_df['Probability (%)'] = (probability_df['Probability (%)'] * 100).round(2)
probability_df = probability_df.sort_values(by='Probability (%)', ascending=False)

print("\nPrediction Probabilities (Highest to Lowest):")
print(probability_df)

print("\n--- Under-18 XGBoost Model Is Complete ---")
