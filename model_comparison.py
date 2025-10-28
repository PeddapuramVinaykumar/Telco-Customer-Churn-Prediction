# model_comparison.py
# ---------------------------------------------------
# Step 7: Model Comparison and Insights
# ---------------------------------------------------

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# -------------------------------
# Load the preprocessed dataset
# -------------------------------
df = pd.read_csv("Telco_Customer_Churn.csv")

# Drop customerID (not useful for prediction)
df.drop('customerID', axis=1, inplace=True)

# Encode categorical features
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

