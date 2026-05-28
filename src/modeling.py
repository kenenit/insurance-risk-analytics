import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
import warnings
warnings.filterwarnings("ignore")


def prepare_features(df: pd.DataFrame):
    """
    Prepare features for modeling.
    Returns X, y and the feature column list.
    """
    df = df.copy()

    # Feature engineering
    df["VehicleAge"] = 2015 - pd.to_numeric(df["RegistrationYear"], errors="coerce") \
        if "RegistrationYear" in df.columns else 0

    # Select features
    feature_cols = [
        "Age", "AnnualIncome", "RiskScore", "AnnualPremium",
        "Deductible", "NCD", "PastClaims", "CustomValueEstimate",
        "Gender", "Province", "VehicleType", "CoverType"
    ]

    # Keep only available columns
    feature_cols = [c for c in feature_cols if c in df.columns]

    X = df[feature_cols].copy()

    # Encode categoricals
    cat_cols = X.select_dtypes(include=["object", "string", "bool"]).columns
    for col in cat_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))

    return X, feature_cols


def train_severity_models(df: pd.DataFrame, test_size=0.2, random_state=42):
    """
    Train Linear Regression, Random Forest, and XGBoost
    on policies where TotalClaims > 0 (severity model).
    """
    # Subset: only policies with claims
    df_claims = df[df["TotalClaims"] > 0].copy()
    print(f"Training on {len(df_claims):,} policies with claims > 0")

    X, feature_cols = prepare_features(df_claims)
    y = df_claims["TotalClaims"].values

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    print(f"Train: {len(X_train):,}  |  Test: {len(X_test):,}")

    results = {}

    # 1. Linear Regression
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    y_pred_lr = lr.predict(X_test)
    results["Linear Regression"] = {
        "model"  : lr,
        "y_pred" : y_pred_lr,
        "rmse"   : round(np.sqrt(mean_squared_error(y_test, y_pred_lr)), 2),
        "r2"     : round(r2_score(y_test, y_pred_lr), 4),
    }

    # 2. Random Forest
    rf = RandomForestRegressor(n_estimators=100, random_state=random_state, n_jobs=-1)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    results["Random Forest"] = {
        "model"  : rf,
        "y_pred" : y_pred_rf,
        "rmse"   : round(np.sqrt(mean_squared_error(y_test, y_pred_rf)), 2),
        "r2"     : round(r2_score(y_test, y_pred_rf), 4),
    }

    # 3. XGBoost
    xgb_model = xgb.XGBRegressor(
        n_estimators=100, learning_rate=0.1,
        max_depth=5, random_state=random_state,
        verbosity=0
    )
    xgb_model.fit(X_train, y_train)
    y_pred_xgb = xgb_model.predict(X_test)
    results["XGBoost"] = {
        "model"  : xgb_model,
        "y_pred" : y_pred_xgb,
        "rmse"   : round(np.sqrt(mean_squared_error(y_test, y_pred_xgb)), 2),
        "r2"     : round(r2_score(y_test, y_pred_xgb), 4),
    }

    return results, X_test, y_test, feature_cols


def print_model_comparison(results: dict):
    """Print a comparison table of all models."""
    print("=" * 50)
    print(f"{'Model':<22} {'RMSE':>10} {'R²':>10}")
    print("=" * 50)
    for name, res in results.items():
        print(f"{name:<22} {res['rmse']:>10,.2f} {res['r2']:>10.4f}")
    print("=" * 50)

    best = min(results, key=lambda k: results[k]["rmse"])
    print(f"\n🏆 Best Model: {best} (lowest RMSE)")
    return best