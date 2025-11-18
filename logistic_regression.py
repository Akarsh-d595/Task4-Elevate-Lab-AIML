import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, roc_curve

# 1. Load Dataset from CSV
# Ensure 'data.csv' is in the same folder as this script
df = pd.read_csv('data.csv')

print("Dataset Loaded. Shape:", df.shape)

# --- DATA PREPROCESSING (Critical for CSVs) ---

# 1. Drop 'id' column if it exists (it's not a feature)
if 'id' in df.columns:
    df = df.drop('id', axis=1)

# 2. Identify Target Column
# The standard Wisconsin dataset usually names the target 'diagnosis' or 'target'
if 'diagnosis' in df.columns:
    target_col = 'diagnosis'
    # Convert 'M' (Malignant) to 1 and 'B' (Benign) to 0 if they are strings
    if df[target_col].dtype == 'object':
        df[target_col] = df[target_col].map({'M': 0, 'B': 1}) # Mapping: 0=Malignant, 1=Benign (or vice versa depending on need)
        # Note: Sklearn's default set uses 0 for Malignant, 1 for Benign. Adjust map as needed.
else:
    # Fallback: assume the column is named 'target'
    target_col = 'target'

# 3. Drop Unnamed columns (common artifact in downloaded CSVs)
df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

# Define Features (X) and Target (y)
X = df.drop(target_col, axis=1)
y = df[target_col]

print(f"Target Column used: '{target_col}'")

# 2. Train/Test Split and Standardize Features
# Split data (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Standardize features (Crucial for Logistic Regression convergence)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. Fit Logistic Regression Model
model = LogisticRegression(random_state=42)
model.fit(X_train_scaled, y_train)

# 4. Evaluation
y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1] # Probability estimates for the positive class

# Metrics
print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred))

roc_auc = roc_auc_score(y_test, y_prob)
print(f"ROC-AUC Score: {roc_auc:.4f}")

# Visualization 1: Confusion Matrix
conf_matrix = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.show()

# Visualization 2: ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC)')
plt.legend(loc="lower right")
plt.show()

# 5. Explain Sigmoid Function & Threshold Tuning
print("\n--- Sigmoid Function Explanation ---")
print("The sigmoid function maps any real-valued number into a range between 0 and 1.")
print("Formula: S(x) = 1 / (1 + e^(-x))")
