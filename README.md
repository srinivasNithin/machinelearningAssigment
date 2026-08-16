# ⚡ Machine Learning Model Evaluation & Tuning Dashboard

An interactive, accessible Streamlit web application for evaluating, comparing, and hyperparameter tuning five core Machine Learning classification algorithms.

---

## 📌 Project Overview

This application allows users to upload custom tabular datasets (CSV/Excel), perform exploratory data analysis, train multiple classification models, analyze key performance metrics, and dynamically tune hyperparameters with real-time feedback.

### Key Features
* **Multi-Format Data Upload:** Supports CSV and Excel (`.xlsx`, `.xls`) files with automatic delimiter and sheet handling.
* **Exploratory Data Analysis (EDA):** Visualizes target class breakdowns and dynamic pairwise feature correlation heatmaps.
* **Comprehensive Metrics Suite:** Computes **Accuracy, AUC, Precision, Recall, F1 Score, and MCC (Matthews Correlation Coefficient)** across Train, Test, and Combined splits.
* **All-Model Comparison Mode:** Evaluates and highlights top-performing classifiers side-by-side on the Test split.
* **Interactive Hyperparameter Tuning (Tab 3):** Enables dynamic parameter adjustments with real-time metric recalculation, sensitivity curves, and kNN elbow plots.
* **High-Contrast Accessible Theme:** Built with WCAG AA-compliant high-contrast styling for clear visibility.

---

## ⚙️ Implemented Classifiers

1. **Logistic Regression** (L1/L2/ElasticNet regularization tuning)
2. **Decision Tree Classifier** (Depth pruning & splitting criterion tuning)
3. **k-Nearest Neighbors (kNN)** (K-value selection, distance metrics & elbow curve)
4. **Gaussian Naive Bayes** (Variance smoothing optimization)
5. **Random Forest Classifier** (Tree estimators & depth tuning)

---

## 🛠️ Setup & Installation Instructions

### Prerequisites
* Python `3.9` or higher
* `pip` package manager

### 1. Clone the Repository
```bash
git clone [https://github.com/srinivasNithin/machinelearningAssigment.git](https://github.com/srinivasNithin/machinelearningAssigment.git)
cd /machinelearningAssigment

### Note: Dataset are taken from opensources only for education purpose and no commerical usage.