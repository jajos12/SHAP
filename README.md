# Codebase Description

This notebook demonstrates a machine learning workflow for binary classification using the Breast Cancer dataset. It includes data loading, model training, and model interpretability using SHAP (SHapley Additive exPlanations).

## Sections:

1.  **Setup and Data Loading:**
    *   Installs the `shap` library.
    *   Imports necessary libraries from `numpy`, `pandas`, `sklearn`, `shap`, and `matplotlib`.
    *   Loads the Breast Cancer dataset using `load_breast_cancer` from `sklearn.datasets`.
    *   Creates a pandas DataFrame `X` for features and a pandas Series `y` for the target variable.
    *   Splits the data into training and testing sets (`X_train`, `X_test`, `y_train`, `y_test`) using `train_test_split`.

2.  **Model Training:**
    *   Trains a Logistic Regression model (`logreg`) on the training data.
    *   Trains a Random Forest Classifier model (`rf`) on the training data.
    *   Calculates and prints the accuracy score for both models on the test data.

3.  **SHAP Analysis:**
    *   Initializes SHAP explainers for both models:
        *   `shap.Explainer` (which uses `LinearExplainer` internally) for the Logistic Regression model.
        *   `shap.TreeExplainer` for the Random Forest model.
    *   Calculates SHAP values for the test set (`X_test`) for both models.
    *   Calculates the mean absolute SHAP value for each feature across the test set for both models to get a measure of global feature importance.

4.  **Visualization:**
    *   Generates SHAP force plots for a sample prediction from both models to visualize individual feature contributions.
    *   Generates SHAP waterfall plots for a sample prediction from both models to show the step-by-step contribution of features from the baseline to the final prediction.
    *   Generates a bar plot to visually compare the global feature importance (mean absolute SHAP values) of features between the Logistic Regression and Random Forest models.

This codebase provides a comprehensive example of training and interpreting two different classification models on a common dataset, allowing for a comparison of their performance and how they utilize features.
