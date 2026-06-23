
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from scipy.stats import shapiro, wilcoxon


# -----------------------------
# Bootstrap CI (mean diff)
# -----------------------------
def bootstrap_ci_mean_diff(diffs, n_boot=5000, ci=0.95, seed=42):
    rng = np.random.RandomState(seed)
    diffs = np.asarray(diffs)
    n = len(diffs)

    boot_means = []
    for _ in range(n_boot):
        sample = rng.choice(diffs, size=n, replace=True)
        boot_means.append(sample.mean())

    alpha = (1 - ci) / 2
    low = np.quantile(boot_means, alpha)
    high = np.quantile(boot_means, 1 - alpha)
    return diffs.mean(), (low, high)


# -----------------------------
# CV skorlarını üret (F1-macro)
# -----------------------------
def cv_scores(model, X, y, n_splits=10, seed=42):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores = []

    for train_idx, test_idx in skf.split(X, y):
        Xtr, Xte = X.iloc[train_idx], X.iloc[test_idx]
        ytr, yte = y[train_idx], y[test_idx]

        model.fit(Xtr, ytr)
        pred = model.predict(Xte)
        scores.append(f1_score(yte, pred, average="macro"))

    return np.array(scores)


# -----------------------------
# Veri: Under 18 + One-Hot
# -----------------------------
file_name = "diabetes_dataset00.csv"
df_full = pd.read_csv(file_name, sep=";")
df = df_full[df_full["Age"] <= 18].copy()

y = df["Target"].values
X = df.drop(columns=["Target"])
X = pd.get_dummies(X, drop_first=True)

le = LabelEncoder()
y_enc = le.fit_transform(y)


# -----------------------------
# Modeller
# -----------------------------
models = {
    "Logistic": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, multi_class="multinomial", solver="lbfgs", random_state=42))
    ]),
    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42))
    ]),
    "MLP": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", MLPClassifier(hidden_layer_sizes=(128,64), max_iter=500, random_state=42))
    ]),
    "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42),
    "XGBoost": XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="mlogloss",
        random_state=42
    )
}


# -----------------------------
# 1) Her model için 10-fold F1 skorları
# -----------------------------
scores = {}
print("\n=== 10-Fold CV F1-macro Scores ===")
for name, model in models.items():
    scores[name] = cv_scores(model, X, y_enc, n_splits=10, seed=42)
    print(f"{name}: mean={scores[name].mean():.4f} | std={scores[name].std():.4f}")


# -----------------------------
# 2) Wilcoxon testi (TÜM MODEL ÇİFTLERİ)
# -----------------------------
print("\n=== Pairwise Wilcoxon Signed-Rank Tests (F1-macro) ===")

model_names = list(scores.keys())
results = []

for i in range(len(model_names)):
    for j in range(i + 1, len(model_names)):
        model_a = model_names[i]
        model_b = model_names[j]

        diffs = scores[model_a] - scores[model_b]

        # Normality check
        sh_p = shapiro(diffs).pvalue

        # Wilcoxon signed-rank
        w_stat, w_p = wilcoxon(diffs)

        # Bootstrap CI
        mean_diff, (ci_low, ci_high) = bootstrap_ci_mean_diff(diffs)

        results.append({
            "Model A": model_a,
            "Model B": model_b,
            "Shapiro p": sh_p,
            "Wilcoxon W": w_stat,
            "Wilcoxon p": w_p,
            "Mean F1 Diff (A-B)": mean_diff,
            "95% CI Low": ci_low,
            "95% CI High": ci_high
        })

        print(f"\n{model_a} vs {model_b}")
        print(f"  Shapiro p = {sh_p:.4g}")
        print(f"  Wilcoxon W = {w_stat:.4g}, p = {w_p:.4g}")
        print(f"  Mean diff (F1) = {mean_diff:.4f}")
        print(f"  95% CI = [{ci_low:.4f}, {ci_high:.4f}]")


    sh_p = shapiro(diffs).pvalue
    w_stat, w_p = wilcoxon(diffs)

    mean_diff, (ci_low, ci_high) = bootstrap_ci_mean_diff(diffs)


    results_df = pd.DataFrame(results)
    print("\n=== SUMMARY TABLE ===")
    print(results_df)
    results_df.to_csv("wilcoxon_pairwise_results.csv", index=False)
    print(f"  Shapiro p = {sh_p:.4g}")
    print(f"  Wilcoxon W = {w_stat:.4g}, p = {w_p:.4g}")
    print(f"  Mean diff (F1) = {mean_diff:.4f}")
    print(f"  95% CI = [{ci_low:.4f}, {ci_high:.4f}]")