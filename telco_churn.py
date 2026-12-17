import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# STEP 1: LOAD DATASET
data = pd.read_csv(
    "WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

print("First Five Records:")
print(data.head())

print("\nDataset Shape:")
print(data.shape)

print("\nDataset Information:")
data.info()
# STEP 2: DATA CLEANING

# Remove customer ID column
data = data.drop('customerID', axis=1)

# Convert TotalCharges into numeric format
data['TotalCharges'] = pd.to_numeric(
    data['TotalCharges'], errors='coerce'
)

# Check missing values
print("\nMissing Values:")
print(data.isnull().sum())

# Remove missing values
data = data.dropna()

# Check dataset after cleaning
print("\nDataset Shape After Cleaning:")
print(data.shape)
 # STEP 3: ENCODING CATEGORICAL DATA

data = pd.get_dummies(data, drop_first=True)

print("\nDataset After Encoding:")
print(data.head())

print("\nNew Dataset Shape:")
print(data.shape)
# STEP 4: FEATURE SELECTION

X = data.drop('Churn_Yes', axis=1)
y = data['Churn_Yes']

print("\nInput Features:")
print(X.head())

print("\nTarget Variable:")
print(y.head())

# STEP 5: TRAIN-TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)
# STEP 6: FEATURE SCALING

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("\nFeature Scaling Completed!")
# STEP 7: LOGISTIC REGRESSION

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

print("\nModel Training Completed!")
# STEP 8: MAKE PREDICTIONS

y_pred = model.predict(X_test)

print("\nPredicted Churn:")
print(y_pred[:10])
# STEP 9: MODEL EVALUATION

print("\nAccuracy:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))
# STEP 10: CONFUSION MATRIX VISUALIZATION

cm = confusion_matrix(y_test, y_pred)

plt.imshow(cm)
plt.title("Customer Churn Prediction")
plt.xlabel("Predicted")
plt.ylabel("Actual")

for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha='center', va='center')

plt.xticks([0, 1], ['No Churn', 'Churn'])
plt.yticks([0, 1], ['No Churn', 'Churn'])

plt.show()