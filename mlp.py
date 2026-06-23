# -*- coding: utf-8 -*-


# ================================================================
#  DIABETES PREDICTION FOR UNDER-18 (Neural Network Only - MLPClassifier)
# ================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
# Scikit-learn Neural Network library only
from sklearn.neural_network import MLPClassifier
import seaborn as sns
from metrics_utils import regression_metrics
from stats_tests import chi_square_many


# --- Data Loading ---
file_name = "diabetes_dataset00.csv"
df_full = pd.read_csv(file_name, sep=';')

# --- Filtering Data for Under 18 ---
df = df_full[df_full['Age'] <= 18].copy()
print(f"Out of a total of {len(df_full)} records, we are working with {len(df)} records that are 18 years and under...")

# --- Developmental Period Column ---
bins = [-float('inf'), 2, 6, 11, 18]
labels = ['Infancy (0-2)', 'Early Childhood (3-6)', 'Second Childhood (7-11)', 'Adolescence (12-18)']
df['Developmental Period'] = pd.cut(df['Age'], bins=bins, labels=labels, right=True)

# --- Data Preparation ---
Y = df['Target']
X = df.drop('Target', axis=1)
X = pd.get_dummies(X, drop_first=True)
model_columns = X.columns  # Save column names for new patient prediction

# --- Label Encoding (convert Y target to numeric) ---
le = LabelEncoder()
Y_encoded = le.fit_transform(Y)

# --- Train/Test Split ---
X_train, X_test, Y_train, Y_test = train_test_split(X, Y_encoded, test_size=0.2, random_state=42)

# --- Scaling (very important for neural networks) ---
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ================================================================
#  NEURAL NETWORK MODEL (MLPClassifier)
# ================================================================

print("\n" + "-" * 50)
print("MLP (NEURAL NETWORK) MODEL TRAINING IS STARTING...")
print("-" * 50)

mlp_model = MLPClassifier(
    hidden_layer_sizes=(128, 64),  # Two hidden layers (128 and 64 neurons)
    activation='relu',             # Activation function
    solver='adam',                 # Optimizer
    alpha=0.001,                   # Regularization
    batch_size=16,                 # Mini-batch size
    learning_rate='adaptive',      # Adaptive learning rate
    max_iter=500,                  # Maximum number of iterations
    random_state=42
)

# The model is trained with scaled data
mlp_model.fit(X_train_scaled, Y_train)

# --- Model Evaluation ---
Y_pred_mlp = mlp_model.predict(X_test_scaled)
mlp_accuracy = accuracy_score(Y_test, Y_pred_mlp)

print("\n" + "-" * 50)
print("MLP (NEURAL NETWORK) MODEL RESULTS")
print("-" * 50)
print(f"Accuracy: {mlp_accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(Y_test, Y_pred_mlp, target_names=le.classes_))

# ================================================================
#  TOP-10 FEATURE IMPORTANCE (MLP)
#  NOTE: Since MLP does not directly provide feature_importances_,
#  approximate importance scores are computed using layer weights
# ================================================================

print("\n--- MLP Feature Importance (Top 10) ---")

# Input layer -> 1st hidden layer weights
weights = mlp_model.coefs_[0]

# Mean of absolute weights for each feature
importance_scores = np.mean(np.abs(weights), axis=1)

# Convert to Series
feature_importance = pd.Series(
    importance_scores,
    index=model_columns
)

# Select the top 10 most important features
top_10 = feature_importance.nlargest(10)


# ==============================
# TOP-10 CORRELATION MATRIX (MLP)
# ==============================
X_test_df = pd.DataFrame(X_test_scaled, columns=model_columns)

top10_cols = list(top_10.index)
corr = X_test_df[top10_cols].corr(method="pearson")

plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="Blues", square=True, cbar=True)
plt.title("Correlation Matrix of the Top 10 Parameters (MLP – Under 18 Population)", fontsize=10)
plt.xlabel("Parameters")
plt.ylabel("Parameters")
plt.tight_layout()
plt.savefig("top10_correlation_matrix_mlp.png", dpi=300)
plt.show()




# Convert to DataFrame
top_10_features = pd.DataFrame({
    "Feature": top_10.index,
    "Importance Score": top_10.values
})

# Print to console
print("\nMLP Model - Top 10 Most Important Features:")
for _, row in top_10_features.iterrows():
    print(f"{row['Feature']} -> {row['Importance Score']:.6f}")

# ================================================================
#  PLOTTING
# ================================================================

plt.figure(figsize=(12, 6))

# SORTING (THE PART WHERE THE ERROR OCCURRED WAS FIXED)
top_10_features_sorted = top_10_features.sort_values(
    by="Importance Score",
    ascending=True
)

plt.barh(
    top_10_features_sorted["Feature"],
    top_10_features_sorted["Importance Score"]
)

plt.title("Most Important Features in Diabetes Type Prediction (Top 10 - MLP)", fontsize=14)
plt.xlabel("Importance Score")
plt.ylabel("Features")

# Print values on bars
for i, row in top_10_features_sorted.iterrows():
    plt.text(
        row["Importance Score"] + 0.0005,
        row["Feature"],
        f"{row['Importance Score']:.4f}",
        va="center"
    )

plt.tight_layout()
plt.savefig("mlp_top10_features.png")
plt.close()

print("\nTop-10 feature plot saved: mlp_top10_features.png")
rmse_mlp, mae_mlp, mse_mlp, nrmse_mlp, r2 = regression_metrics(Y_test, Y_pred_mlp)

print("Performance Metrics")
print(f"RMSE  : {rmse_mlp:.3f}")
print(f"MAE   : {mae_mlp:.3f}")
print(f"MSE   : {mse_mlp:.3f}")
print(f"NRMSE : {nrmse_mlp:.3f}")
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



# ================================================================
#  NEW PATIENT PREDICTION (WITH MLP MODEL)
# ================================================================
print("\n" + "-" * 50)
print("NEW PATIENT PREDICTION (MLP MODEL)")
print("-" * 50)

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

# --- Preparing New Patient Data ---
new_patient_df = pd.DataFrame([new_patient_data])
new_patient_df['Developmental Period'] = pd.cut(
    new_patient_df['Age'], bins=bins, labels=labels, right=True
)
new_patient_df = pd.get_dummies(new_patient_df, drop_first=True)
# Match training columns
new_patient_df = new_patient_df.reindex(columns=model_columns, fill_value=0)
# Transform using the scaler used in training
new_patient_scaled = scaler.transform(new_patient_df)

# --- Prediction ---
prediction = mlp_model.predict(new_patient_scaled)[0]
predicted_class = le.classes_[prediction]
prediction_prob = mlp_model.predict_proba(new_patient_scaled)[0]

print(f"\nPredicted Diabetes Type for the New Patient: {predicted_class}")
print("\nProbabilities (%):")
for i, c in enumerate(le.classes_):
    print(f"{c}: {prediction_prob[i]*100:.2f}%")

print("\n--- Neural Network Only Model Completed ---")
