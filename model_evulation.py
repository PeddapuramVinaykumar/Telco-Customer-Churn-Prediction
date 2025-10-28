
#Model Evaluation & Insights Summary


import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load and preprocess data
df = pd.read_csv("Telco_Customer_Churn.csv")
df.drop('customerID', axis=1, inplace=True)
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.fillna(df['TotalCharges'].median(), inplace=True)
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
df = pd.get_dummies(df, drop_first=True)

# Split data
X = df.drop('Churn', axis=1)
y = df['Churn']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Models
log_reg = LogisticRegression(max_iter=1000)
rf_model = RandomForestClassifier(random_state=42)

log_reg.fit(X_train, y_train)
rf_model.fit(X_train, y_train)

# Predictions
y_pred_lr = log_reg.predict(X_test)
y_pred_rf = rf_model.predict(X_test)

# Evaluation Metrics
print("\nLogistic Regression Model Results:")
print("Accuracy:", round(accuracy_score(y_test, y_pred_lr)*100, 2), "%")
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred_lr))
print("\nClassification Report:\n", classification_report(y_test, y_pred_lr))

print("\n Random Forest Model Results:")
print("Accuracy:", round(accuracy_score(y_test, y_pred_rf)*100, 2), "%")
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred_rf))
print("\nClassification Report:\n", classification_report(y_test, y_pred_rf))

# Compare
acc_lr = accuracy_score(y_test, y_pred_lr)
acc_rf = accuracy_score(y_test, y_pred_rf)
better_model = "Random Forest" if acc_rf > acc_lr else "Logistic Regression"

print("\n Better Performing Model:", better_model)
