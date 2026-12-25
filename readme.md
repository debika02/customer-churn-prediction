
# Customer Churn Prediction Using Machine Learning

## 1. Project Overview

Customer Churn Prediction is a supervised machine learning
project that predicts whether a telecom customer is likely
to discontinue the company's services.

The project uses customer demographics, subscribed services,
contract information, tenure and billing details to identify
potential customer churn.

## 2. Problem Statement

Customer churn can negatively affect a company's revenue.

The objective is to develop a binary classification model
that identifies customers who are likely to leave.

The prediction classes are:

- 0: Customer will not churn.
- 1: Customer will churn.

## 3. Dataset

Dataset: IBM Telco Customer Churn

The dataset contains 7,043 customer records and 21 columns.

It includes:
- Customer information
- Internet and phone services
- Contract details
- Payment methods
- Monthly and total charges
- Churn status

## 4. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

## 5. Machine Learning Workflow

1. Import required libraries.
2. Load the dataset.
3. Explore and understand the data.
4. Clean missing and invalid values.
5. Separate input features and target variable.
6. Identify numerical and categorical features.
7. Perform data preprocessing.
8. Split data into training and testing sets.
9. Train the Logistic Regression model.
10. Evaluate model performance.
11. Visualize the confusion matrix.
12. Save the trained model.

## 6. Algorithm

Logistic Regression

Logistic Regression is a supervised learning algorithm
used for classification problems.

It estimates the probability of a customer belonging
to the churn class.

## 7. Evaluation Metrics

The model is evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

Actual evaluation results will be added after execution.

## 8. How to Run the Project

### Clone the repository

git clone YOUR_REPOSITORY_URL

### Install dependencies

pip install -r requirements.txt

### Run the project

python main.py

## 9. Future Improvements

- Perform detailed exploratory data analysis.
- Compare multiple classification algorithms.
- Perform hyperparameter tuning.
- Improve model recall and precision.
- Develop an interactive Streamlit application.
- Deploy the model.

## 10. Author

Your Name
