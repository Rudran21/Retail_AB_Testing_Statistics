import numpy as np
from scipy.stats import shapiro, levene


def assign_ab_groups(df, column_name="promotion_group", seed=42):
    """
    Randomly assigns control and treatment groups for A/B testing.
    """
    np.random.seed(seed)
    df[column_name] = np.random.choice(
        ["control", "treatment"],
        size=len(df),
        p=[0.5, 0.5]
    )
    return df


def cohens_d(control, treatment):
    """
    Computes Cohen's d for two independent samples.
    """
    mean_diff = treatment.mean() - control.mean()

    pooled_std = np.sqrt(
        ((len(control) - 1) * control.std()**2 +
         (len(treatment) - 1) * treatment.std()**2)
        / (len(control) + len(treatment) - 2)
    )

    return mean_diff / pooled_std


def eta_squared(groups, overall_mean):
    """
    Computes Eta Squared (η²) for one-way ANOVA.
    """
    ss_between = sum(
        len(group) * (group.mean() - overall_mean) ** 2
        for group in groups.values()
    )

    ss_total = sum(
        (value - overall_mean) ** 2
        for group in groups.values()
        for value in group
    )

    return ss_between / ss_total


def check_normality(series, sample_size=300, seed=42):
    """
    Performs Shapiro-Wilk test on a random sample.
    """
    np.random.seed(seed)
    sample = series.sample(sample_size)
    stat, p_value = shapiro(sample)
    return stat, p_value


def check_variance_homogeneity(*groups):
    """
    Performs Levene’s test for equal variances.
    """
    stat, p_value = levene(*groups)
    return stat, p_value
