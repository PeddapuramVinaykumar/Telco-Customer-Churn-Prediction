#Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

#Load Dataset 
df = pd.read_csv("Telco_Customer_Churn.csv")   # keep your file in same folder
print(" Dataset loaded successfully!")
print("Shape:", df.shape)
print(df.head())

#Data Pre-processing 
# Drop customerID (not useful for prediction)
df.drop('customerID', axis=1, inplace=True)

# Convert TotalCharges to numeric
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

# Handle missing values
df.fillna(df.mean(numeric_only=True), inplace=True)

# Convert categorical variables to numeric (One-Hot Encoding)
df = pd.get_dummies(df, drop_first=True)
if 'Churn_Yes' in df.columns:
    df.rename(columns={'Churn_Yes': 'Churn'}, inplace=True)

print("\n Data preprocessing completed!")
print("New shape after encoding:", df.shape)

#EDA (Visualization)
plt.figure(figsize=(8,5))
sns.countplot(x='Churn', data=df, palette='coolwarm')
plt.title("Customer Churn Distribution")
plt.xlabel("Churn (0 = No, 1 = Yes)")
plt.ylabel("Count")
plt.show()

print("\n EDA completed!")


#Model Building & Evaluation

print("\n===== Step 5: Model Building and Evaluation =====")

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 5.1 Split the data
X = df.drop('Churn', axis=1)
y = df['Churn']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(" Data successfully split!")
print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)

# 5.2 Train Random Forest Model
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    class_weight='balanced',
    random_state=42
)
model.fit(X_train, y_train)
print("\n Model training completed!")

# 5.3 Predictions
y_pred = model.predict(X_test)

# 5.4 Evaluation
accuracy = accuracy_score(y_test, y_pred)
print(f"\n Model Accuracy: {accuracy*100:.2f}%\n")
print(" Classification Report:")
print(classification_report(y_test, y_pred))

# 5.5 Confusion Matrix
plt.figure(figsize=(5,4))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("confusion_matrix.png")
plt.show()

# 5.6 Feature Importance
feature_importances = pd.Series(model.feature_importances_, index=X.columns)
top_features = feature_importances.nlargest(10)

print("\n Top 10 Important Features in Predicting Churn:")
print(top_features)

plt.figure(figsize=(8,5))
top_features.plot(kind='barh', color='teal')
plt.title("Top 10 Important Features in Churn Prediction")
plt.xlabel("Feature Importance")
plt.ylabel("Feature")
plt.savefig("top10_features.png")
plt.show()

