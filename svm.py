
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from sklearn.inspection import permutation_importance
from sklearn.svm import SVC
import time
import seaborn as sns
from metrics_utils import regression_metrics
from stats_tests import chi_square_many


print("\n--- SVM Model (Under 18 Population) ---")

# ===============================
# DATA LOADING
# ===============================
file_name = "diabetes_dataset00.csv"
df_full = pd.read_csv(file_name, sep=';')

# Only patients under 18 years old
df = df_full[df_full['Age'] <= 18].copy()
print(f"Out of a total of {len(df_full)} records, the model is trained on {len(df)} records for individuals aged 18 and under...")

# ===============================
# ADD DEVELOPMENTAL STAGE
# ===============================
bins = [-float('inf'), 2, 6, 11, 18]
labels = [
    'Infancy (0-2)',
    'Early Childhood (3-6)',
    'Middle Childhood (7-11)',
    'Adolescence (12-18)'
]

# USE ASCII column name – avoids Unicode bugs ❗
df['Developmental Period'] = pd.cut(
    df['Age'],
    bins=bins,
    labels=labels,
    right=True
)

# ===============================
# X - Y SPLIT
# ===============================
Y = df['Target']
X = df.drop('Target', axis=1)

# One-hot encoding
X = pd.get_dummies(X, drop_first=True)

# Save column names
model_columns = list(X.columns)

# Label encoding
le = LabelEncoder()
Y_encoded = le.fit_transform(Y)

# ===============================
# TRAIN - TEST SPLIT
# ===============================
X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y_encoded,
    test_size=0.2,
    random_state=42
)

# ===============================
# STANDARDIZATION
# ===============================
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ===============================
# SVM MODEL TRAINING
# ===============================
print("\n" + "-" * 50)
print("SVM Model Training Started...")
print("-" * 50)

start_time = time.time()

svm_model = SVC(
    kernel='rbf',
    C=1.0,
    gamma='scale',
    probability=True,
    random_state=42
)

svm_model.fit(X_train, Y_train)

# ===============================
# PREDICTION
# ===============================
Y_pred_svm = svm_model.predict(X_test)


svm_accuracy = accuracy_score(Y_test, Y_pred_svm)
end_time = time.time()

print(f"SVM Training Time: {end_time - start_time:.2f} seconds")
print(f"Accuracy: {svm_accuracy:.4f}")

print("\nClassification Report (SVM):")
print(classification_report(
    Y_test,
    Y_pred_svm,
    target_names=le.classes_,
    zero_division=0
))

# ===============================
# FEATURE IMPORTANCE - FAST VERSION
# ===============================

# Take a small random sample from the test set
sample_size = 600   # sufficient + fast
idx = np.random.choice(len(X_test), sample_size, replace=False)

X_sample = X_test[idx]
Y_sample = Y_test[idx]

r = permutation_importance(
    svm_model,
    X_sample,
    Y_sample,
    n_repeats=3,     # 3 instead of 10
    random_state=42,
    n_jobs=-1
)

feature_importance = pd.Series(
    r.importances_mean,
    index=model_columns
)

top_10_svm = feature_importance.nlargest(10)

print("\nSVM - Permutation Top 10 Features:")
print(top_10_svm)


# ==============================
# TOP 10 CORRELATION MATRIX (SVM)
# ==============================
X_test_df = pd.DataFrame(X_test, columns=model_columns)

top10_cols = list(top_10_svm.index)
corr = X_test_df[top10_cols].corr(method="pearson")

plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="Blues", square=True, cbar=True)
plt.title("Correlation Matrix of the Top 10 Parameters (SVM – Under 18 Population)", fontsize=10)
plt.xlabel("Parameters")
plt.ylabel("Parameters")
plt.tight_layout()
plt.savefig("top10_correlation_matrix_svm.png", dpi=300)
plt.show()







top_10_svm_sorted = top_10_svm.sort_values(ascending=True)

# 2. Visualization
plt.figure(figsize=(12, 6))

# Bar chart
top_10_svm_sorted.plot(kind='barh', color='darkblue')  # Dark blue chosen for SVM

plt.title(
    'Top 10 Most Important Features in Diabetes Prediction (SVM Permutation Importance)',
    fontsize=10,
    fontweight='bold'
)
plt.xlabel('Feature Importance (Decrease in F1 Score)', fontsize=14)
plt.ylabel('Features', fontsize=14)
plt.grid(axis='x', linestyle='--', alpha=0.6)

# 3. Write score values on each bar
# Logic reused from the XGBoost code
for i, (feature, value) in enumerate(top_10_svm_sorted.items()):
    plt.text(
        value + 0.001,
        i,
        f"{value:.4f}",
        va='center',
        fontsize=10
    )

plt.tight_layout()
plt.savefig("svm_permutation_importance_top10_under18.png")
plt.show() 

# --- Summary ---
print("\n" + "=" * 60)
print("UPDATED SVM PERMUTATION IMPORTANCE VISUALIZATION GENERATED.")
print("=" * 60)

rmse_svm, mae_svm, mse_svm, nrmse_svm, r2 = regression_metrics(Y_test, Y_pred_svm)

print("Performance Metrics")
print(f"RMSE  : {rmse_svm:.3f}")
print(f"MAE   : {mae_svm:.3f}")
print(f"MSE   : {mse_svm:.3f}")
print(f"NRMSE : {nrmse_svm:.3f}")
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






# ===============================
# NEW PATIENT PREDICTION
# ===============================
print("\n--- NEW PATIENT PREDICTION (SVM Model) ---")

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

# Convert to DataFrame
new_patient_df = pd.DataFrame([new_patient_data])

# Add developmental stage
new_patient_df['Developmental Period'] = pd.cut(
    new_patient_df['Age'],
    bins=bins,
    labels=labels,
    right=True
)

# One-hot encoding
new_patient_df = pd.get_dummies(new_patient_df, drop_first=True)

# Complete missing columns
new_patient_df = new_patient_df.reindex(
    columns=model_columns,
    fill_value=0
)

# Scaling
new_patient_scaled = scaler.transform(new_patient_df)

# Prediction
prediction = svm_model.predict(new_patient_scaled)[0]
predicted_class = le.classes_[prediction]

probabilities = svm_model.predict_proba(new_patient_scaled)[0]

print(f"\nPredicted Diabetes Type for the New Patient: {predicted_class}")

probability_df = pd.DataFrame(
    probabilities,
    index=le.classes_,
    columns=['Probability (%)']
)

probability_df['Probability (%)'] = (probability_df['Probability (%)'] * 100).round(2)

probability_df = probability_df.sort_values(
    by='Probability (%)',
    ascending=False
)

print("\nPrediction Probabilities (Highest → Lowest):")
print(probability_df)


print("\n--- SVM Model for Under 18 Population Completed ---")