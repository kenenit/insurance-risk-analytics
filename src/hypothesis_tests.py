import pandas as pd
import numpy as np
from scipy import stats


def test_claim_frequency(df, group_col, group_a, group_b):
    """
    Chi-squared test for claim frequency difference between two groups.
    Claim frequency = proportion of policies with at least one claim.
    """
    df = df.copy()
    df["HasClaim"] = (df["TotalClaims"] > 0).astype(int)

    a = df[df[group_col] == group_a]["HasClaim"]
    b = df[df[group_col] == group_b]["HasClaim"]

    # Contingency table
    a_claim    = a.sum()
    a_no_claim = len(a) - a_claim
    b_claim    = b.sum()
    b_no_claim = len(b) - b_claim

    contingency = [[a_claim, a_no_claim],
                   [b_claim, b_no_claim]]

    chi2, p_value, dof, expected = stats.chi2_contingency(contingency)

    freq_a = a.mean()
    freq_b = b.mean()

    return {
        "test"       : "Chi-Squared",
        "kpi"        : "Claim Frequency",
        "group_a"    : group_a,
        "group_b"    : group_b,
        "freq_a"     : round(freq_a, 4),
        "freq_b"     : round(freq_b, 4),
        "difference" : round(freq_b - freq_a, 4),
        "chi2"       : round(chi2, 4),
        "p_value"    : round(p_value, 6),
        "dof"        : dof,
        "reject_h0"  : p_value < 0.05,
    }


def test_claim_severity(df, group_col, group_a, group_b):
    """
    Two-sample t-test for claim severity difference between two groups.
    Claim severity = average claim amount given a claim occurred.
    """
    df_claims = df[df["TotalClaims"] > 0].copy()

    a = df_claims[df_claims[group_col] == group_a]["TotalClaims"]
    b = df_claims[df_claims[group_col] == group_b]["TotalClaims"]

    t_stat, p_value = stats.ttest_ind(a, b, equal_var=False)

    return {
        "test"       : "Welch t-test",
        "kpi"        : "Claim Severity",
        "group_a"    : group_a,
        "group_b"    : group_b,
        "mean_a"     : round(a.mean(), 2),
        "mean_b"     : round(b.mean(), 2),
        "difference" : round(b.mean() - a.mean(), 2),
        "t_stat"     : round(t_stat, 4),
        "p_value"    : round(p_value, 6),
        "n_a"        : len(a),
        "n_b"        : len(b),
        "reject_h0"  : p_value < 0.05,
    }


def test_margin(df, group_col, group_a, group_b):
    """
    Two-sample t-test for margin difference between two groups.
    Margin = TotalPremium - TotalClaims.
    """
    a = df[df[group_col] == group_a]["Margin"]
    b = df[df[group_col] == group_b]["Margin"]

    t_stat, p_value = stats.ttest_ind(a, b, equal_var=False)

    return {
        "test"       : "Welch t-test",
        "kpi"        : "Margin",
        "group_a"    : group_a,
        "group_b"    : group_b,
        "mean_a"     : round(a.mean(), 2),
        "mean_b"     : round(b.mean(), 2),
        "difference" : round(b.mean() - a.mean(), 2),
        "t_stat"     : round(t_stat, 4),
        "p_value"    : round(p_value, 6),
        "n_a"        : len(a),
        "n_b"        : len(b),
        "reject_h0"  : p_value < 0.05,
    }


def print_result(result):
    """Pretty print a hypothesis test result."""
    print("=" * 55)
    print(f"TEST          : {result['test']}")
    print(f"KPI           : {result['kpi']}")
    print(f"Group A       : {result['group_a']}")
    print(f"Group B       : {result['group_b']}")
    print("-" * 55)

    if result["kpi"] == "Claim Frequency":
        print(f"Freq A        : {result['freq_a']:.4f} ({result['freq_a']*100:.2f}%)")
        print(f"Freq B        : {result['freq_b']:.4f} ({result['freq_b']*100:.2f}%)")
        print(f"Difference    : {result['difference']:.4f}")
        print(f"Chi2 Statistic: {result['chi2']}")
        print(f"Degrees of Fr.: {result['dof']}")
    else:
        print(f"Mean A        : {result['mean_a']:,.2f}")
        print(f"Mean B        : {result['mean_b']:,.2f}")
        print(f"Difference    : {result['difference']:,.2f}")
        print(f"t-statistic   : {result['t_stat']}")
        if "n_a" in result:
            print(f"Sample A (n)  : {result['n_a']}")
            print(f"Sample B (n)  : {result['n_b']}")

    print(f"p-value       : {result['p_value']}")
    print("-" * 55)
    decision = "✅ REJECT H0" if result["reject_h0"] else "❌ FAIL TO REJECT H0"
    print(f"Decision      : {decision} (α = 0.05)")
    print("=" * 55)