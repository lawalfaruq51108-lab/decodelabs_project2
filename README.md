# Iris Species Classification Model
**DecodeLabs Industrial Training - Project 2**

## Overview
This project is a machine learning prototype developed to autonomously classify Iris flowers into their correct species based on morphological measurements (sepal and petal dimensions). It transitions away from hard-coded heuristic rules, utilizing data-driven predictive modeling to achieve taxonomic classification.

## Technical Architecture
*   **Language:** Python 3
*   **Data Handling:** Pandas, NumPy
*   **Machine Learning Engine:** Scikit-learn (K-Nearest Neighbors Classifier)
*   **Visualization:** Matplotlib, Seaborn
*   **Data Preprocessing:** Standardized using `StandardScaler` to ensure uniform variance and zero mean prior to model training.

## The Process
1.  **Data Ingestion:** Loaded the benchmark Iris dataset (`sklearn.datasets`).
2.  **Structural Split:** Partitioned the data into an 80% Training Set and a 20% Validation Set to prevent data leakage and evaluate real-world accuracy.
3.  **Algorithmic Training:** Instantiated and trained a K-Nearest Neighbors (KNN) algorithm ($K=3$).
4.  **Evaluation:** Generated predictions on the unseen validation data.

## Results & Diagnostics
The prototype achieved **100% Accuracy** on the validation subset. 

To ensure the model did not suffer from class imbalance issues, advanced diagnostic metrics were generated:
*   **Precision, Recall, and F1-Score:** 1.00 across all target classes.
*   **Confusion Matrix:** A visual heatmap was rendered using Seaborn to plot True Positives and True Negatives, confirming zero misclassifications across the test phase.

## How to Run
Ensure you have the required dependencies installed:
```bash
pip install pandas scikit-learn matplotlib seaborn
