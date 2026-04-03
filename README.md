# 🩺 Gallstone Disease Classification — ML Pipeline

> A machine learning pipeline for binary classification of gallstone disease using clinical and metabolic features. Trained and evaluated four models with hyperparameter tuning, MLflow experiment tracking, and explainability via SHAP and LIME.

---

## 📋 Table of Contents

- [Problem Statement](#problem-statement)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Pipeline Overview](#pipeline-overview)
- [Models & Hyperparameter Tuning](#models--hyperparameter-tuning)
- [Results](#results)
- [Explainability](#explainability)
- [Key Findings & Limitations](#key-findings--limitations)
- [Setup & Usage](#setup--usage)
- [Dependencies](#dependencies)
- [References](#references)

---

## 🎯 Problem Statement

Gallstone disease is a common condition that causes abdominal pain and is typically diagnosed using imaging techniques such as ultrasonography, CT scans, or MRI — all of which are expensive and may not work for all patient groups. This project explores whether machine learning can serve as a **cost-effective, data-driven alternative** to classify patients as having gallstone disease or not.

---

## 📊 Dataset

| Property        | Value                        |
|-----------------|------------------------------|
| Source          | UCI Gallstone Dataset        |
| Total Samples   | 319                          |
| Positive Cases  | 161 (Gallstone Present)      |
| Negative Cases  | 158 (Healthy)                |
| Features        | 38 (age, gender, BMI, CRP, VFA, Vitamin D, glucose, triglycerides, LDL, HDL, and more) |
| Target Column   | `Gallstone Status` (0 = No, 1 = Yes) |

The dataset is fairly balanced and already clean, requiring no heavy preprocessing beyond scaling.

---

## 📁 Project Structure

```
gallstone-ml/
│
├── dataset-uci.csv              # Raw dataset
├── Mohammad_Sammour_ML.ipynb    # Main notebook (full pipeline)
├── Mohammad_Sammour_ML.docx     # Written report with analysis
└── README.md
```

---

## 🔄 Pipeline Overview

```
Raw Data
   │
   ├── EDA (class balance, boxplots, correlation heatmap)
   │
   ├── Train/Test Split
   │     └── Stratified | 70% train / 30% test | random_state=42
   │
   ├── Scaling
   │     └── RobustScaler (median + IQR, less sensitive to outliers)
   │
   ├── Model Training + Hyperparameter Tuning
   │     ├── XGBoost       → RandomizedSearchCV (cv=5)
   │     ├── Random Forest → GridSearchCV (cv=5)
   │     ├── SVM           → GridSearchCV (cv=5)
   │     └── Logistic Reg  → GridSearchCV (cv=5)
   │
   ├── MLflow Experiment Tracking
   │
   └── Explainability
         ├── SHAP (global + local)
         └── LIME (local, per-instance)
```

### Why RobustScaler?
RobustScaler was chosen over StandardScaler or MinMaxScaler because it uses the **median and IQR** instead of the mean and standard deviation. This makes it resilient to outliers — which is expected in medical datasets with skewed distributions (e.g., CRP levels).

### Why Stratified Split?
With only 319 samples, a purely random split could produce unrepresentative class distributions in either the train or test set. Stratified split ensures both sets maintain the original ~50/50 class ratio, leading to more reliable evaluation.

---

## ⚙️ Models & Hyperparameter Tuning

### XGBoost — RandomizedSearchCV

| Hyperparameter       | Values Searched                          | Best Value |
|----------------------|------------------------------------------|------------|
| `learning_rate`      | [0.01, 0.05, 0.1, 0.2, 0.5]             | 0.2        |
| `max_depth`          | [3, 4, 5, 6, 7]                          | 5          |
| `n_estimators`       | randint(100, 450, 10)                    | 331        |
| `reg_alpha` (L1)     | [0, 0.01, 0.1, 1]                        | 1          |
| `min_child_weight`   | [5, 10, 15]                              | 10         |
| `subsample`          | [0.6, 0.8, 1.0]                          | 0.8        |
| `colsample_bytree`   | [0.6, 0.8, 1.0]                          | 1.0        |
| `reg_lambda` (L2)    | [0.5, 1, 2, 5]                           | 5          |
 
### Random Forest — GridSearchCV
 
| Hyperparameter       | Values Searched           | Best Value |
|----------------------|---------------------------|------------|
| `n_estimators`       | [100, 200, 300, 500]      | 100        |
| `max_depth`          | [10, 20, 30, 50]          | 30         |
| `min_samples_split`  | [5, 7, 10]                | 5          |
| `min_samples_leaf`   | [4, 6, 8]                 | 4          |
| `max_features`       | ['sqrt', 'log2']          | 'sqrt'     |
 
### SVM — GridSearchCV
 
| Hyperparameter | Values Searched                    | Best Value |
|----------------|------------------------------------|------------|
| `C`            | [0.1, 1, 10, 100]                  | 10         |
| `gamma`        | ['scale', 0.01, 0.05, 0.1, 1]     | 0.01       |
| `kernel`       | ['rbf', 'linear', 'poly']          | 'rbf'      |
 
### Logistic Regression — GridSearchCV
 
| Hyperparameter | Values Searched                | Best Value  |
|----------------|--------------------------------|-------------|
| `C`            | [0.01, 0.1, 1, 10, 100]       | 100         |
| `penalty`      | ['l2']                         | 'l2'        |
| `solver`       | ['lbfgs', 'liblinear', 'saga'] | 'liblinear' |
| `max_iter`     | [500, 1000]                    | 500         |

All models used **AUC as the primary refit metric** and **5-fold cross-validation** during tuning.

---

## 📈 Results

### Test Set Performance (Best Hyperparameters)

| Model               | Accuracy | Precision | Recall | F1-Score | AUC   |
|---------------------|----------|-----------|--------|----------|-------|
| **SVM** ⭐           | **85.4%**| **88.6%** | 81.2%  | **84.7%**| **91.2%** |
| XGBoost             | 83.3%    | 83.3%     | **83.3%** | 83.3% | 90.7% |
| Random Forest       | 81.2%    | 81.2%     | 81.2%  | 81.6%    | 88.9% |
| Logistic Regression | 81.2%    | 81.2%     | 81.2%  | 81.2%    | 88.1% |

### Key Observations

- **SVM** is the best overall model — highest accuracy, precision, F1, and AUC.
- **XGBoost** leads in recall (83.3%), making it the best option when minimizing false negatives is the priority (e.g., clinical screening).
- **Random Forest** shows strong signs of overfitting (training AUC ~98% vs test AUC ~89%).
- **Logistic Regression** achieves the most stable results with minimal train/test variance — best interpretability baseline.

---

## 🔍 Explainability

Two XAI techniques were applied to the **final SVM model** to provide clinical transparency.

### SHAP (SHapley Additive exPlanations)

SHAP uses a game-theoretic approach to compute the contribution of each feature to every individual prediction.

- **Summary Plot (Global):** The top contributors to predictions are **CRP**, **BM (Body Mass)**, and **Vitamin D**.
  - High CRP values strongly push predictions toward gallstone disease.
  - High Vitamin D and BM levels show an **inverse** (protective) relationship with the disease.
- **Waterfall Plot (Local):** For a specific patient, the model shifted from a base prediction of 0.55 to a final prediction of 0.90, driven primarily by BM.

### LIME (Local Interpretable Model-Agnostic Explanations)

LIME approximates the complex model locally around a specific prediction using a simpler interpretable model.

- For the SVM: LIME reported **90% confidence** in the positive prediction. Top driving features: obesity, VFA (Visceral Fat Area), and BM.
- For comparison with Random Forest: Only ~50% confidence on the same instance, with feature interpretations **contradicting** the SVM — evidence that Random Forest learned incorrect relationships from overfitting.

### Why Explainability Matters in Healthcare

- Doctors can verify model logic against clinical knowledge (e.g., if the model flags gender as the main driver, it signals a corrupted model).
- SHAP helps identify correlated but distinct biomarkers (e.g., VFA vs. general obesity).
- LIME explanations are patient-facing — easily digestible for non-technical medical staff.
- Catching model "surprises" early (e.g., CRP showing inverse relationship) prompts data quality review before deployment.

---

## 🧠 Key Findings & Limitations

### Findings
- SVM is the recommended model for clinical deployment (as a complementary screening tool, not a replacement for imaging).
- The most clinically significant features are **CRP, BMI/Body Mass, and Visceral Fat Area**.
- Ensemble methods (XGBoost, Random Forest) are prone to overfitting on small medical datasets.

### Limitations

| Limitation                  | Impact                                                                 |
|-----------------------------|------------------------------------------------------------------------|
| Small dataset (n=319)       | High overfitting risk, especially for tree-based methods               |
| No feature engineering      | Potential multicollinearity and noise from irrelevant features         |
| Recall of 81.2% (SVM)       | ~19% of actual cases missed — not yet safe for standalone diagnostics  |
| Small CV folds (~45 samples)| Unstable performance estimates; high variance across folds             |

### Areas for Improvement
- Acquire a larger dataset to reduce overfitting in ensemble models.
- Collaborate with medical domain experts for informed feature selection.
- Increase CV folds to 10 for more stable validation.
- Apply stronger regularization to XGBoost and carefully prune Random Forest.

---

## 🚀 Setup & Usage

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/gallstone-ml.git
cd gallstone-ml
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Add the Dataset

Place `dataset-uci.csv` in the root directory.

### 4. Run the Notebook

```bash
jupyter notebook Mohammad_Sammour_ML.ipynb
```

### 5. View MLflow Experiments (Optional)

```bash
mlflow ui
```

Then open `http://localhost:5000` in your browser to explore logged runs, metrics, and model artifacts.

---

## 📦 Dependencies

```
pandas
numpy
matplotlib
seaborn
scikit-learn
xgboost
mlflow
shap
lime
jupyter
```

Install all at once:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost mlflow shap lime jupyter
```

---

## 📚 References

- GeeksforGeeks (2025). *What is Data Cleaning?* https://www.geeksforgeeks.org/data-analysis/what-is-data-cleaning/
- scikit-learn developers (2025). *RobustScaler*. https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.RobustScaler.html
- GeeksforGeeks (2025). *Feature Selection Techniques in Machine Learning*. https://www.geeksforgeeks.org/machine-learning/feature-selection-techniques-in-machine-learning/
- GeeksforGeeks (2025). *F1 Score in Machine Learning*. https://www.geeksforgeeks.org/machine-learning/f1-score-in-machine-learning/
- Chugh, V. (2024). *AUC and the ROC Curve in Machine Learning*. https://www.datacamp.com/tutorial/auc

---

*Project by Mohammad Sammour*
