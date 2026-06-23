# stats_tests.py
import pandas as pd
from scipy.stats import chi2_contingency

def chi_square_feature_vs_target(df: pd.DataFrame, feature: str, target: str = "Target"):
    """
    Categorical feature vs categorical target Chi-Square independence test.
    """
    table = pd.crosstab(df[feature], df[target])  # contingency table
    chi2, p, dof, expected = chi2_contingency(table)

    result = {
        "feature": feature,
        "chi2": chi2,
        "p_value": p,
        "dof": dof,
        "min_expected": expected.min(),
        "table": table
    }
    return result


def chi_square_many(df: pd.DataFrame, features: list, target: str = "Target"):
    results = []
    for f in features:
        r = chi_square_feature_vs_target(df, f, target)
        results.append(r)

    # özet tablo
    summary = pd.DataFrame([{
        "feature": r["feature"],
        "chi2": r["chi2"],
        "p_value": r["p_value"],
        "dof": r["dof"],
        "min_expected": r["min_expected"],
    } for r in results]).sort_values("p_value")

    return summary, results
