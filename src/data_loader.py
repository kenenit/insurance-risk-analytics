import pandas as pd
import os


def load_data(filepath: str) -> pd.DataFrame:
    """Load the insurance dataset from a CSV or txt file."""
    ext = os.path.splitext(filepath)[1].lower()

    if ext == ".csv":
        df = pd.read_csv(filepath, low_memory=False)
    elif ext == ".txt":
        df = pd.read_csv(filepath, sep="|", low_memory=False)
    else:
        raise ValueError(f"Unsupported file type: {ext}")

    print(f"✅ Data loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")
    return df


def inspect_data(df: pd.DataFrame) -> None:
    """Print a structured summary of the dataframe."""
    print("=" * 50)
    print("SHAPE:", df.shape)
    print("=" * 50)

    print("\n--- DATA TYPES ---")
    print(df.dtypes)

    print("\n--- MISSING VALUES (top 20) ---")
    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    missing_pct = (missing / len(df) * 100).round(2)
    print(pd.DataFrame({"Missing": missing, "Pct%": missing_pct}).head(20))

    print("\n--- NUMERICAL SUMMARY ---")
    print(df.describe().T)

    print("\n--- SAMPLE ROWS ---")
    print(df.head(3))


def compute_derived_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Add LossRatio and Margin columns to the dataframe."""
    df = df.copy()
    df["LossRatio"] = df["TotalClaims"] / df["TotalPremium"].replace(0, float("nan"))
    df["Margin"] = df["TotalPremium"] - df["TotalClaims"]
    print("✅ Derived metrics added: LossRatio, Margin")
    return df