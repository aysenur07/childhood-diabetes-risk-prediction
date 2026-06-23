import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt
import time
import seaborn as sns
from metrics_utils import regression_metrics
from stats_tests import chi_square_many

print("--- Logistic Regression Model (Under 18 Years Old) ---")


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


model_columns = X.columns

le = LabelEncoder()
Y_encoded = le.fit_transform(Y)


X_train, X_test, Y_train, Y_test = train_test_split(X, Y_encoded, test_size=0.2, random_state=42)


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


print("\n" + "-" * 50)
print("LOGISTIC REGRESSION MODEL TRAINING IS STARTING...")
print("-" * 50)
start_time = time.time()

lr_model = LogisticRegression(max_iter=1000, random_state=42, multi_class='multinomial', solver='lbfgs')
lr_model.fit(X_train_scaled, Y_train)

Y_pred_lr = lr_model.predict(X_test_scaled)
lr_accuracy = accuracy_score(Y_test, Y_pred_lr)
end_time = time.time()

print(f"Logistic Regression Training Duration: {end_time - start_time:.2f} second")
print(f"Accuracy: {lr_accuracy:.4f}")
print("\nClassification Report (Logistic Regression):")
print(classification_report(Y_test, Y_pred_lr, target_names=le.classes_, zero_division=0))



feature_importances = pd.Series(np.max(np.abs(lr_model.coef_), axis=0), index=model_columns)
top_10_features = feature_importances.nlargest(10)
print("\n-------------------------------------------------")
print("Most Effective Prediction Traits (Top 10) (Under 18):")
print(top_10_features)


# =================================
# TOP 10 CORRELATION MATRIX (LOGREG)
# =================================
X_test_df = pd.DataFrame(X_test_scaled, columns=model_columns)

top10_cols = list(top_10_features.index)
corr = X_test_df[top10_cols].corr(method="pearson")

plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="Blues", square=True, cbar=True)
plt.title("Correlation Matrix of the Top 10 Parameters (Logistic Regression – Under 18 Population)", fontsize=10)
plt.xlabel("Parameters")
plt.ylabel("Parameters")
plt.tight_layout()
plt.savefig("top10_correlation_matrix_logistic.png", dpi=300)
plt.show()


plt.figure(figsize=(12,6))

top_10_features_sorted = top_10_features.sort_values(ascending=True)

top_10_features_sorted.plot(kind='barh')

plt.title('Key Factors in Diabetes Type Prediction (Under 18)', fontsize=16)
plt.xlabel('Feature Importance', fontsize=14)
plt.ylabel('Features', fontsize=14)

# Use enumerate so the labels match exactly
for i, (feature, value) in enumerate(top_10_features_sorted.items()):
    plt.text(
        value + 0.001,
        i,
        f"{value:.4f}",
        va='center',
        fontsize=5
    )

plt.tight_layout()
plt.savefig("logistic_feature_importance_top10_18under_.png")
# plt.show()
plt.close()


print("--------------------------------------------------")

rmse_lr, mae_lr, mse_lr, nrmse_lr ,r2 = regression_metrics(Y_test, Y_pred_lr)

print("Performance Metrics")
print(f"RMSE  : {rmse_lr:.3f}")
print(f"MAE   : {mae_lr:.3f}")
print(f"MSE   : {mse_lr:.3f}")
print(f"NRMSE : {nrmse_lr:.3f}")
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




print("\nNEW PATIENT ESTIMATION (Under 18 Model)")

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
new_patient_scaled = scaler.transform(new_patient_df)


prediction = lr_model.predict(new_patient_scaled)[0]
prediction_class = le.classes_[prediction]
prediction_probability = lr_model.predict_proba(new_patient_scaled)[0]

print(f"\nEstimated Type of Diabetes for the New Patient: {prediction_class}")

probability_df = pd.DataFrame(prediction_probability, index=le.classes_, columns=['Probability (%)'])
probability_df['Probability (%)'] = (probability_df['Probability (%)']*100).round(2)
probability_df = probability_df.sort_values(by='Probability (%)', ascending=False)

print("\nPrediction Probabilities (Highest to Lowest):")
print(probability_df)

print("\n--- The Under-18 Model is Complete.---")
