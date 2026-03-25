# Customer Churn Analysis

This project analyzes telecom customer churn and builds baseline machine learning models to predict which customers are most likely to leave. The goal is to connect data work to a clear business question: how can a company identify at-risk customers and improve retention efforts?

## Project Overview

Customer churn is expensive because retaining an existing customer is usually cheaper than acquiring a new one. In this project, I:

- cleaned and prepared customer-level churn data
- explored churn patterns across contracts, charges, and tenure
- engineered features for modeling
- trained classification models to predict churn
- compared model performance and summarized business insights

## Dataset

The project is set up for the IBM Telco Customer Churn dataset:

- Source: [IBM customer churn sample dataset](https://github.com/IBM/telco-customer-churn-on-icp4d)
- Raw CSV expected path: `data/raw/Telco-Customer-Churn.csv`

Use the download script in `src/download_data.py` to fetch the CSV automatically.

## Repository Structure

```text
customer-churn-analysis/
|-- README.md
|-- INTERVIEW_ANSWER.md
|-- requirements.txt
|-- .gitignore
|-- data/
|   |-- raw/
|   `-- processed/
|-- notebooks/
|   `-- customer_churn_walkthrough.ipynb
|-- outputs/
|   |-- figures/
|   `-- results/
`-- src/
    |-- download_data.py
    |-- preprocess.py
    `-- train_model.py
```

## Skills Demonstrated

- Python
- pandas
- exploratory data analysis
- feature engineering
- data cleaning
- scikit-learn pipelines
- model evaluation
- business-oriented communication

## How To Run

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Download the dataset:

```bash
python src/download_data.py
```

4. Train the baseline models:

```bash
python src/train_model.py
```

5. Open the notebook for the project narrative:

```bash
jupyter notebook notebooks/customer_churn_walkthrough.ipynb
```

## Modeling Approach

The project compares two common baseline models:

- Logistic Regression
- Random Forest Classifier

Evaluation metrics include:

- accuracy
- precision
- recall
- F1 score
- ROC AUC

The best model is selected by ROC AUC and its feature importance output is saved to `outputs/results/feature_importance.csv`.

## Example Business Questions

- Which customer groups are most likely to churn?
- Do month-to-month contracts have higher churn risk?
- How do monthly charges and tenure relate to churn?
- Which variables matter most in a baseline predictive model?

## Results

After training both baseline models on a holdout test set, logistic regression performed best:

- Logistic Regression: accuracy `0.8055`, F1 `0.6040`, ROC AUC `0.8419`
- Random Forest: accuracy `0.7821`, F1 `0.5341`, ROC AUC `0.8217`

The strongest churn-related signals in the best model included:

- shorter customer tenure
- contract type, especially month-to-month vs. two-year plans
- monthly charges
- total charges
- internet service type

These results suggest that retention efforts should focus on newer customers, customers on flexible contracts, and customers facing higher monthly bills.

## Interview Framing

If an interviewer asks, "Describe a data project you've worked on," use this project to explain:

- the business problem
- the data source
- how you cleaned and explored the data
- why you chose your models
- what the results mean for decision-making

There is a ready-to-use answer in `INTERVIEW_ANSWER.md`.

## Next Improvements

- add cross-validation
- tune hyperparameters
- create a dashboard in Tableau or Power BI
- add SHAP or model explainability analysis
- deploy a lightweight prediction app with Streamlit
