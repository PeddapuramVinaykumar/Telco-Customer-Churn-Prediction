# feature_importance.py
# ----------------------------------------------
# Step 8: Feature Importance and Insights
# ----------------------------------------------

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
import seaborn as sns

# Load processed data (same preprocessing logic as before)
df = pd.read_csv("Telco_Customer_Churn.csv")

# Clean data
df.drop('customerID', axis=1, inplace=True)
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.fillna(df['TotalCharges'].median(), inplace=True)

# Encode target variable
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

# One-hot encode categorical columns
df = pd.get_dummies(df, drop_first=True)

# Split into X and y
X = df.drop('Churn', axis=1)
y = df['Churn']

# Train Random Forest to get feature importances
rf = RandomForestClassifier(random_state=42)
rf.fit(X, y)

# Get feature importance values
importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)

# Display top 10 features
print("\nTop 10 Important Features Influencing Churn:\n")
print(importances.head(10))

# Plot feature importance
plt.figure(figsize=(10,6))
sns.barplot(x=importances.head(10), y=importances.head(10).index, palette='coolwarm')
plt.title("Top 10 Important Features Influencing Customer Churn")
plt.xlabel("Feature Importance Score")
plt.ylabel("Feature")
plt.show()
