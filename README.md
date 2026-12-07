# Student Test Score Prediction | Machine Learning

A machine learning project that predicts students' **exam scores** based on demographic, academic, and lifestyle characteristics.

The project focuses on building a structured regression workflow, from initial data inspection and validation to preprocessing, hyperparameter optimization, model evaluation, and prediction submission.

## 🎯 Project Overview

The objective is to develop a regression model capable of predicting students' exam scores based on factors such as study habits, class attendance, sleep patterns, and academic characteristics.

**Target variable:** `exam_score`

- Continuous numerical value representing the student's exam score.

**Dataset:**

- Training samples: 630,000
- Test samples: 270,000
- Input features: 11

## 🛠️ Technologies & Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- LightGBM

## ⚙️ Project Workflow

### 1. Data Loading & Validation

- Loaded training and testing datasets.
- Inspected dataset dimensions and feature distributions.
- Validated column alignment between training and testing datasets.
- Checked for missing values and duplicate records.
- Inspected numerical distributions and potential outliers.
- Generated boxplots for numerical feature analysis.
- Checked categorical features for inconsistent values and anomalies.

### 2. Data Preprocessing

- Target separation: Separated `exam_score` from the predictive features.
- Feature identification: Automatically identified numerical and categorical columns.
- Categorical encoding: Applied OneHotEncoder to categorical features.
- Numerical preprocessing: Numerical features passed through unchanged.
- Missing values: No imputation required.
- Outlier treatment: No outlier removal required.

**Important:** Initial data inspection revealed no missing values, duplicate records, numeric outliers, or categorical anomalies. Therefore, no manual data cleaning was necessary.

A Scikit-learn Pipeline combines preprocessing and model training, ensuring that categorical encoding is fitted independently within each cross-validation fold to prevent data leakage.

### 3. Cross-Validation

Implemented **5-Fold K-Fold Cross-Validation** to evaluate model performance across different training and validation subsets.

- `n_splits`: 5
- `shuffle`: True
- `random_state`: 42

Evaluation metrics:

- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- R² (Coefficient of Determination)

RMSE was selected as the primary model selection metric.

### 4. Model Training & Evaluation

Used **LightGBM Regressor** with GridSearchCV for hyperparameter optimization.

The evaluated configuration included:

- `n_estimators`: [200, 300, 500]
- `learning_rate`: [0.03, 0.05]
- `num_leaves`: [15, 31, 50]
- `max_depth`: [-1, 10]

GridSearchCV evaluated 36 hyperparameter combinations across 5 folds, resulting in **180 model fits**.

The best model was selected using negative RMSE as the optimization metric.

### 5. Prediction & Submission

- Generated predictions on 270,000 unseen test samples.
- Rounded predictions to 3 decimal places.
- Preserved the original test IDs.
- Created the final submission DataFrame.
- Validated submission dimensions and column names.
- Checked for missing values and duplicate IDs.
- Exported the final predictions to CSV.

## 📊 Model Performance

**5-Fold Cross-Validation Results:**

| Metric | Score |
|---|---:|
| MAE | 6.9983 |
| RMSE | 8.7737 |
| R² | 0.7849 |

**Best evaluated parameters:**

```python
{
    'n_estimators': 500,
    'learning_rate': 0.05,
    'num_leaves': 50,
    'max_depth': -1
}
```

## 📁 Project Structure

```text
student_test_score_prediction/
│
├── student_test_score_prediction.ipynb
├── requirements.txt
├── README.md
└── .gitignore
```

Dataset files and generated submissions can be excluded from the repository using `.gitignore`.

## 🚀 How to Run

### 1. Clone the repository

```bash
git clone https://github.com/harutyun0avanesyan/student_test_score_predicting
cd student_test_score_prediction
```

### 2. Install dependencies

Make sure Python is installed, then run:

```bash
pip install -r requirements.txt
```

### 3. Download the dataset

Download the dataset from its original source.

Place the following files in the project root directory:

```text
train.csv
test.csv
```

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open `student_test_score_prediction.ipynb` and run all cells.

The notebook will generate `submission.csv` containing the final predictions.

## 💡 Key Takeaways

This project provided practical experience with:

- Exploratory Data Analysis (EDA).
- Data validation and quality inspection.
- Numerical and categorical feature identification.
- Automated categorical encoding using OneHotEncoder.
- Scikit-learn preprocessing pipelines.
- Leakage prevention during cross-validation.
- 5-Fold Cross-Validation.
- LightGBM regression.
- Hyperparameter optimization using GridSearchCV.
- Model evaluation using MAE, RMSE, and R².
- Prediction generation and submission validation.

---

**Author:** Harutyun Avanesyan

**Project Type:** Supervised Machine Learning | Regression
