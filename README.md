# Task 4: Binary Classification using Logistic Regression
### Predicting Breast Cancer Malignancy

## 📌 Project Overview
This project implements a **Logistic Regression** model to perform binary classification on the **Breast Cancer Wisconsin (Diagnostic) Dataset**. The objective is to predict whether a tumor is **Malignant (0)** or **Benign (1)** based on varying features computed from digitized images of a fine needle aspirate (FNA) of a breast mass.

This repository demonstrates the end-to-end machine learning workflow: data loading, preprocessing (scaling), model training, threshold tuning, and comprehensive evaluation.

---

## 📂 Dataset Details
We utilize the `sklearn.datasets.load_breast_cancer` dataset.
* **Features:** 30 numeric features (e.g., mean radius, mean texture, mean smoothness).
* **Target:** Binary classification.
    * `0`: Malignant (Cancerous)
    * `1`: Benign (Non-Cancerous)
* **Total Samples:** 569

---

## ⚙️ Methodology & Workflow

### 1. Data Preprocessing
* **Train/Test Split:** The data is split into an 80% training set and a 20% testing set to evaluate performance on unseen data.
* **Feature Scaling (Standardization):**
    * We use `StandardScaler` to normalize features (Mean = 0, Variance = 1).
    * **Why?** Logistic Regression uses optimization algorithms (like Gradient Descent) to find the best weights. If features have vastly different ranges (e.g., "Area" is 1000+ while "Smoothness" is 0.01), the model struggles to converge. Scaling ensures all features contribute equally.

### 2. The Model: Logistic Regression
Logistic Regression is a statistical method for predicting binary classes. Unlike Linear Regression, which outputs continuous values, Logistic Regression outputs a probability between 0 and 1.

#### The Sigmoid Function
The core of this model is the **Sigmoid Activation Function**, which maps any real-valued input into a probability.

$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

* **$z$**: The input (linear combination of weights and features).
* **$\sigma(z)$**: The output probability (0 to 1).



[Image of Sigmoid function graph]


* **Interpretation:** If $\sigma(z) \ge 0.5$, the model predicts **Class 1**. If $\sigma(z) < 0.5$, it predicts **Class 0**.

---

## 📊 Evaluation & Results

### 1. Metrics Used
* **Precision:** Of all positive predictions, how many were actually positive?
* **Recall (Sensitivity):** Of all actual positive cases, how many did we catch?
* **F1-Score:** Harmonic mean of Precision and Recall.
* **ROC-AUC:** The Area Under the Receiver Operating Characteristic Curve. Represents the degree of separability. A score closer to 1.0 indicates a perfect model.

### 2. Domain Specific Context (Medical Diagnosis)
In a medical context like Cancer detection, **Recall is often more critical than Precision**.
* **False Negative:** We predict a patient is healthy (Benign), but they actually have cancer (Malignant). This is life-threatening.
* **False Positive:** We predict cancer, but they are healthy. This causes anxiety but is not immediately fatal.

*This project explores how moving the decision threshold can minimize False Negatives.*

---

## 🛠️ Installation & Usage

### Prerequisites
Ensure you have Python installed along with the following libraries:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
