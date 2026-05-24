import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def plot_numerical_distributions(df: pd.DataFrame, columns: list, figsize=(16, 10)):
    """Plot histograms for numerical columns."""
    fig, axes = plt.subplots(len(columns), 1, figsize=figsize)
    if len(columns) == 1:
        axes = [axes]
    for ax, col in zip(axes, columns):
        df[col].dropna().hist(bins=50, ax=ax, color="steelblue", edgecolor="white")
        ax.set_title(f"Distribution of {col}", fontsize=13)
        ax.set_xlabel(col)
        ax.set_ylabel("Frequency")
    plt.tight_layout()
    plt.show()


def plot_categorical_counts(df: pd.DataFrame, columns: list, figsize=(16, 5)):
    """Plot bar charts for categorical columns."""
    for col in columns:
        fig, ax = plt.subplots(figsize=figsize)
        order = df[col].value_counts().index[:20]
        sns.countplot(data=df, y=col, order=order, palette="Blues_r", ax=ax)
        ax.set_title(f"Top Categories: {col}", fontsize=13)
        ax.set_xlabel("Count")
        plt.tight_layout()
        plt.show()


def plot_loss_ratio_by_group(df: pd.DataFrame, group_col: str, figsize=(12, 5)):
    """Bar chart of average Loss Ratio by a grouping column."""
    grouped = df.groupby(group_col)["LossRatio"].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=figsize)
    grouped.plot(kind="bar", ax=ax, color="coral", edgecolor="white")
    ax.set_title(f"Average Loss Ratio by {group_col}", fontsize=13)
    ax.set_ylabel("Avg Loss Ratio")
    ax.set_xlabel(group_col)
    ax.axhline(1.0, color="red", linestyle="--", label="Break-even (LR=1)")
    ax.legend()
    plt.tight_layout()
    plt.show()


def plot_premium_vs_claims(df: pd.DataFrame, hue_col: str = None, sample_n: int = 5000):
    """Scatter plot of TotalPremium vs TotalClaims."""
    sample = df.sample(min(sample_n, len(df)), random_state=42)
    fig, ax = plt.subplots(figsize=(10, 6))
    if hue_col:
        for label, group in sample.groupby(hue_col):
            ax.scatter(group["TotalPremium"], group["TotalClaims"],
                       alpha=0.4, label=label, s=15)
        ax.legend(title=hue_col, bbox_to_anchor=(1, 1))
    else:
        ax.scatter(sample["TotalPremium"], sample["TotalClaims"],
                   alpha=0.4, color="steelblue", s=15)
    ax.set_title("TotalPremium vs TotalClaims", fontsize=13)
    ax.set_xlabel("TotalPremium")
    ax.set_ylabel("TotalClaims")
    plt.tight_layout()
    plt.show()


def plot_boxplots(df: pd.DataFrame, columns: list, figsize=(16, 5)):
    """Box plots for outlier detection."""
    fig, axes = plt.subplots(1, len(columns), figsize=figsize)
    if len(columns) == 1:
        axes = [axes]
    for ax, col in zip(axes, columns):
        df[[col]].boxplot(ax=ax)
        ax.set_title(f"Boxplot: {col}", fontsize=12)
    plt.tight_layout()
    plt.show()