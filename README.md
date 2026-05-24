# Insurance Risk Analytics

End-to-End Insurance Risk Analytics and Predictive Modeling project for AlphaCare Insurance Solutions (ACIS).

## Project Overview

This project focuses on analyzing historical car insurance data to:

- Understand risk patterns
- Discover low-risk customer segments
- Perform hypothesis testing
- Build predictive models for claim severity and pricing

## Project Structure

```text
insurance-risk-analytics/
├── .github/
├── data/
├── notebooks/
├── reports/
├── src/
├── tests/
├── README.md
├── requirements.txt
├── dvc.yaml
```

## Tasks

### Task 1
- Git & GitHub setup
- Exploratory Data Analysis (EDA)
- Data quality assessment
- Visualizations

### Task 2
- Data Version Control (DVC)
- Reproducible data pipeline

### Task 3
- A/B Hypothesis Testing

### Task 4
- Statistical Modeling and Risk-Based Pricing

## Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- DVC

## Author

10 Academy KAIM Week 3 Challenge

## Data Version Control (DVC)

This project uses DVC to version and track datasets.

### Setup DVC Remote
```bash
dvc remote add -d localstorage C:\dvc-storage
```

### Reproduce the Data Pipeline
```bash
# Pull the raw dataset
dvc pull

# To get the cleaned version specifically
dvc checkout data/insurance_data_cleaned.csv.dvc
```

### Data Versions
- `insurance_data.csv` — raw dataset (10,000 rows x 20 columns)
- `insurance_data_cleaned.csv` — cleaned dataset (10,000 rows x 21 columns)