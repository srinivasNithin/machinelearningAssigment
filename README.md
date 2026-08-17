# ⚡ Project Owner Details
* **Name**: **Srinivasa Nithin Y N S**
* **BITSID**: **2025AC05204**

---

## 📌 Problem Statement

"Sourced from the UCI Machine Learning Repository, this dataset aggregates student records across diverse undergraduate degree programs—including technology, nursing, management, design, and education—from a higher education institution.

The primary problem statement is to formulate early-stage predictive models for student retention and academic achievement. By combining baseline pre-enrollment attributes (demographics, socio-economic status, and prior academic history) with early performance metrics from the first and second semesters, the goal is to classify student outcomes into one of three categories (Dropout, Enrolled, or Graduate). The machine learning workflow specifically addresses the challenge of substantial class imbalance to ensure robust identification of students at risk of dropping out.

📌 Dataset Overview
* **Total Records (Instances)**: 4,424
* **Total Features**: 36
* **Missing Values**: 0 (Fully complete dataset)
* **Target Task**: Multi-Class Classification (Graduate, Dropout, Enrolled)

![alt text](image-1.png)

Feature Set Correlation matrix is visible in the app page which is hosted. That image size is big as feature set is huge. Please review it from the app page.

---

**Repository:** [machinelearningAssigment](https://github.com/srinivasNithin/machinelearningAssigment.git)

---

## ⚙️ Models

1. **Logistic Regression** (L1/L2/ElasticNet regularization tuning)
2. **Decision Tree Classifier** (Depth pruning & splitting criterion tuning)
3. **k-Nearest Neighbors (kNN)** (K-value selection, distance metrics & elbow curve)
4. **Gaussian Naive Bayes** (Variance smoothing optimization)
5. **Random Forest Classifier** (Tree estimators & depth tuning)

![alt text](image.png)

---
## 💡 Observations
# Model Performance Analysis

| Model | Analysis |
|---|---|
| **Logistic Regression** | **Alignment with Linear Separation:** An accuracy of **76.84%** and a weighted F1 score of **0.7531** indicate that the dataset contains strong linear decision boundaries separating successful student completions from dropouts.<br><br>**Exploitation of Core Predictors:** The model effectively leverages direct linear relationships present in key academic milestone variables, such as 1st- and 2nd-semester approved credits (*r* = 0.53–0.62).<br><br>**Balanced Matrix Metrics:** An MCC score of **0.6150** and an ROC AUC of **0.8961** demonstrate consistent classification performance across both majority (*Graduate*) and minority (*Enrolled*) classes, with low computational complexity. |
| **Decision Tree** | **Rule-Based Decision Nodes:** An accuracy of **75.59%** demonstrates the model's ability to construct effective rule splits near the root node using primary predictors such as tuition payment status and credit completion rates.<br><br>**Step-Function Probability Output:** An ROC AUC of **0.8624** and an MCC of **0.5952** reflect the discrete nature of a single decision tree, which partitions feature space using axis-aligned splits that produce hard leaf assignments rather than smooth probability distributions.<br><br>**Class Balance Performance:** An F1 score of **0.7386** demonstrates stable performance, although high leaf-level variance can affect predictions along ambiguous decision boundaries. |
| **kNN** | **Impact of Feature Space Dimensionality:** An accuracy of **67.91%** and an MCC score of **0.4632** reflect the challenge of calculating Euclidean distances across 36 features simultaneously, illustrating the **curse of dimensionality**.<br><br>**Distance Noise Sensitivity:** Uninformative or weak background features, such as macroeconomic indicators, introduce distance noise. This can cause data points to appear nearly equidistant in high-dimensional space and confuse class-boundary assignments.<br><br>**Threshold Ranking:** An ROC AUC of **0.8118** indicates moderate probability-ordering ability, while an F1 score of **0.6651** points to difficulty in cleanly separating the minority *Enrolled* class from adjacent outcomes. |
| **Naive Bayes** | **Conditional Independence Assumption:** An accuracy of **65.99%** and an MCC score of **0.4303** illustrate the impact of applying a strong independence assumption to tabular academic data.<br><br>**Multicollinearity Distortion:** Strong feature correlations, such as *r* = 0.90 between 1st- and 2nd-semester completed units, violate the conditional independence assumption. This can cause the model to multiply redundant probability evidence and produce overconfident class-assignment errors.<br><br>**Global Probability Distribution:** An ROC AUC of **0.8131** confirms reasonable overall ranking ability across threshold levels, even though final discrete class assignments may be distorted by correlated feature weighting. |
| **Random Forest (Ensemble)** | **Class Discrimination:** An ROC AUC score of **0.9043** indicates a strong capability to rank predicted probabilities accurately across decision thresholds for the three target outcomes: *Graduate*, *Dropout*, and *Enrolled*.<br><br>**Confusion Matrix Stability:** An MCC score of **0.6152** demonstrates well-balanced predictive quality across the cells of the multi-class confusion matrix, indicating robustness against target-class imbalance.<br><br>**Handling Non-Linearity & Feature Interactions:** The ensemble architecture uses random feature sub-sampling across trees, helping mitigate the effects of highly collinear features, such as 1st- and 2nd-semester credit approvals, while capturing complex interactions among demographic, financial, and academic predictors. |
| **Overall Winner for My Dataset** | **Random Forest (Ensemble)**<br><br>Random Forest achieves the highest MCC score, demonstrating that its accuracy is not artificially inflated by over-predicting the majority *Graduate* class. It maintains high fidelity across the difficult-to-classify *Enrolled* minority class.<br><br>Random Forest wins because of its superior probability ranking (**ROC AUC = 0.9043**), higher precision (**0.7547**), and maximum reliability across imbalanced outcomes (**MCC = 0.6152**). |

## Conclusion

**Random Forest (Ensemble) is the best-performing model for this dataset.** It provides the strongest overall combination of class discrimination, robustness to class imbalance, and ability to capture non-linear relationships and feature interactions. Its ROC AUC of **0.9043** and MCC of **0.6152** make it the most reliable choice among the evaluated models.



## 🛠️ Setup & Installation Instructions

### Prerequisites
* Python `3.9` or higher
* `pip` package manager

### 1. Clone the Repository
```bash
git clone [https://github.com/srinivasNithin/machinelearningAssigment.git](https://github.com/srinivasNithin/machinelearningAssigment.git)
cd /machinelearningAssigment

### Note: Dataset are taken from opensources only for education purpose and no commerical usage.