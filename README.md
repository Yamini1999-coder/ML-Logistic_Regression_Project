# Breast Cancer Detection Project

This project focuses on building a machine learning model to detect breast cancer based on features computed from digitized images of fine needle aspirate (FNA) of a breast mass. The goal is to classify tumors as either benign (non-cancerous) or malignant (cancerous).

**Dataset**

The dataset used is the Breast Cancer Wisconsin (Diagnostic) Dataset, which contains 30 features representing various characteristics of the cell nuclei (e.g., radius, texture, perimeter, area, smoothness) calculated from FNA images.

**1. Methodology**

**Exploratory Data Analysis (EDA):**

* Initial data inspection (.head(), .info(), .describe(), .shape).

* Visualization of feature distributions (histograms, scatter plots, box plots) to understand patterns and relationships between features and the target variable.

* Correlation analysis using heatmaps to identify highly correlated features within malignant and benign groups.

**2. Data Preprocessing:**

* **Feature Scaling Correction:** A critical aspect of this project involved correctly implementing StandardScaler to prevent data leakage. Initially, scaling was incorrectly applied to the entire dataset before the train-test split. This was rectified by ensuring StandardScaler was fitted only on the training data (X_train) and then used to transform both X_train and X_test.

**3. Model Training:**

A Logistic Regression model was chosen for classification.
The model was trained on the preprocessed training data (X_train, y_train).

**4. Model Evaluation:**

* **Accuracy Score:** Evaluated the model's performance on the unseen test set.
* **Confusion Matrix:** Provided a detailed breakdown of true positives, true negatives, false positives, and false negatives.
* **Classification Report:** Offered precision, recall, and F1-score for each class.
* **Cross-Validation with Pipeline:** A Pipeline incorporating StandardScaler and LogisticRegression was used with 5-fold stratified cross-validation to ensure unbiased evaluation and prevent data leakage.

**Key Outcomes**
* The Logistic Regression model achieved high accuracy and demonstrated robust predictive capability.
* Correct implementation of feature scaling addressed data leakage, leading to reliable model evaluation and improved trustworthiness.
Cross-validation confirmed the model's stability and robust performance, with consistent accuracy across different data folds.
The project highlights the importance of correct data preprocessing steps, particularly feature scaling, to ensure reliable model evaluation and avoid misleading performance metrics due to data leakage.
