# AlphaCare Insurance Solutions — Interim Report
**Week 3 Challenge | 10 Academy AI Mastery**  
**Date:** May 2026  
**Author:** [Your Name]

---

## 1. Business Understanding

AlphaCare Insurance Solutions (ACIS) is preparing for aggressive growth in the 
South African auto-insurance market. The goal of this project is to analyse 18 
months of historical car insurance claim data (Feb 2014 – Aug 2015) to:

- Identify **low-risk customer segments** where premiums could be reduced to 
  attract new clients
- Validate key hypotheses about risk drivers across provinces, zip codes, and gender
- Build predictive models for claim severity and dynamic premium optimization

Two core metrics anchor the analysis:
- **Loss Ratio** = TotalClaims / TotalPremium — measures portfolio profitability
- **Margin** = TotalPremium − TotalClaims — measures per-policy profit contribution

---

## 2. Data Overview

The dataset contains **10,000 policies** with the following key groups:

| Group | Key Fields |
|-------|-----------|
| Client | CustomerID, Age, Gender, AnnualIncome |
| Location | Province, ZipCode |
| Vehicle | VehicleType, AutoMake, VehicleModel, CustomValueEstimate |
| Plan | CoverType, AnnualPremium, Deductible |
| Claims | TotalPremium, TotalClaims, ClaimAmount, Claimed |

**Data Quality:**
- No missing values found
- No duplicate rows detected
- All data types correctly assigned after cleaning

---

## 3. EDA Findings

### 3.1 Portfolio Overview
- The dataset covers 10,000 policies across multiple provinces in South Africa
- TotalPremium and TotalClaims are right-skewed with significant outliers
- The portfolio Loss Ratio varies significantly across segments

### 3.2 Geographic Trends
- Loss Ratio varies meaningfully across provinces indicating regional risk differences
- Some provinces show consistently higher average claim amounts
- Premium levels do not always correspond to claim risk — suggesting pricing gaps

### 3.3 Vehicle Analysis
- Certain vehicle makes are associated with significantly higher average claim amounts
- Vehicle type is a strong differentiator of both premium and claim severity

### 3.4 Gender Analysis
- Average Loss Ratio, TotalPremium and TotalClaims differ between Male and Female 
  policyholders
- This difference will be formally tested in Task 3 hypothesis testing

### 3.5 Temporal Trends
- Claim frequency and severity show variation over the 18-month period
- Some months exhibit Loss Ratios above 1.0 indicating unprofitable periods

### 3.6 Key Outliers
- TotalClaims contains extreme outliers that could skew predictive modeling
- CustomValueEstimate also shows high-value outliers requiring treatment

---

## 4. Data Version Control (DVC)

DVC was initialized to ensure full reproducibility and auditability of the data 
pipeline — a critical requirement in regulated industries like insurance.

**Two data versions are tracked:**
- `insurance_data.csv` — raw dataset
- `insurance_data_cleaned.csv` — cleaned dataset with standardized columns

**To reproduce the data pipeline:**
```bash
dvc remote add -d localstorage C:\dvc-storage
dvc pull
```

---

## 5. Next Steps

- **Task 3:** Formally test hypotheses about risk differences across provinces, 
  zip codes, and gender using chi-squared tests, t-tests, and z-tests
- **Task 4:** Build Linear Regression, Random Forest, and XGBoost models to 
  predict claim severity and optimize premiums
- Apply SHAP analysis to interpret model predictions in business terms