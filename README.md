# Titanic Survival Prediction

## Project Overview

This project aims to predict passenger survival during the Titanic disaster using supervised machine learning techniques. It investigates how demographic and socioeconomic characteristics relate to survival outcomes and compares multiple classification models to identify the best-performing model.

The project covers exploratory data analysis, feature engineering, data preprocessing, model selection, and performance evaluation.

[View the Full Jupyter Notebook](Titanic_Survival_Prediction.ipynb)

## Dataset

The dataset is obtained from the [Kaggle Titanic Machine Learning Competition](https://www.kaggle.com/competitions/titanic).

- **Training dataset:** 891 passengers with known survival outcomes
- **Testing dataset:** 418 passengers with unknown survival outcomes
- **Target variable:** `Survived` (0 = Did not survive, 1 = Survived)

### Key Features

| Feature | Description |
|---------|-------------|
| Pclass | Passenger ticket class |
| Sex | Passenger gender |
| Age | Passenger age |
| SibSp | Number of siblings and spouses aboard |
| Parch | Number of parents and children aboard |
| Fare | Passenger ticket fare |
| Cabin | Cabin number |
| Embarked | Port of embarkation |

## Methodology

### 1. Exploratory Data Analysis (EDA)

- Analyzed survival rates across gender and passenger classes.
- Investigated relationships between passenger characteristics and survival outcomes.
- Visualized differences in survival rates across passenger groups.

### 2. Data Preprocessing and Feature Engineering

#### Missing Value Treatment

- Imputed missing ages using the median age within each passenger title.
- Replaced missing and zero fares with the first quartile of fares within each passenger class.
- Filled missing embarkation values with Southampton.

#### Feature Engineering

- **Title:** Extracted and consolidated passenger titles from names.
- **Total Family:** Calculated the total number of relatives aboard using `SibSp` and `Parch`.
- **Cabin Availability:** Created a binary indicator representing whether cabin information was recorded.
- **Cabin Deck:** Extracted deck information from cabin numbers.
- **Log Fare:** Applied a logarithmic transformation to reduce fare skewness.

#### Feature Transformation

- One-hot encoding for categorical variables
- Standardization using `StandardScaler`
- Principal Component Analysis (PCA) for feature transformation and dimensionality reduction

### 3. Model Development

The following classification models were implemented and compared.

- **Rule-Based Baseline:** Predicted survival using historical survival rates grouped by gender, passenger class, and embarkation information.
- **Logistic Regression:** Estimated survival probabilities using selected passenger characteristics.
- **Random Forest:** Combined multiple decision trees to capture nonlinear relationships and feature interactions.

Additional techniques were evaluated to address class imbalance and improve predictive performance.

- Synthetic Minority Oversampling Technique (SMOTE)
- Balanced class weighting
- Principal Component Analysis (PCA)

### 4. Model Selection and Evaluation

The labeled dataset was divided into a training set and a holdout validation set.

| Dataset | Observations | Percentage |
|---------|-------------:|-----------:|
| Training | 623 | 70% |
| Holdout Validation | 268 | 30% |

Repeated three-fold cross-validation with five repetitions was performed on the training set, resulting in 15 validation folds for each candidate model.

Data preprocessing and oversampling were performed within individual training folds to prevent data leakage.

Models were evaluated using:

- Classification Accuracy
- Cross-Validation Accuracy
- Confusion Matrix
- Kaggle Leaderboard Accuracy

## Results

### Model Comparison

| Model | Mean CV Accuracy |
|-------|-----------------:|
| Rule-Based Baseline | 82.34% |
| Logistic Regression | 81.19% |
| Logistic Regression + SMOTE | 77.46% |
| Logistic Regression + Class Weighting | 77.37% |
| Logistic Regression + PCA | 81.18% |
| Logistic Regression + PCA + SMOTE | 76.13% |
| Logistic Regression + PCA + Class Weighting | 78.36% |
| Random Forest (150 Trees) | 83.34% |
| Random Forest (150 Trees) + PCA | 83.63% |
| Balanced Random Forest (225 Trees) | 83.37% |
| **Balanced Random Forest (200 Trees)** | **83.69%** |

### Best-Performing Model

The Random Forest classifier with balanced class weights achieved the highest mean cross-validation accuracy.

**Selected hyperparameters**

| Hyperparameter | Value |
|----------------|-------|
| n_estimators | 200 |
| max_depth | 5 |
| class_weight | balanced |
| random_state | 145 |

### Final Performance

| Evaluation Metric | Accuracy |
|-------------------|---------:|
| Mean Cross-Validation Accuracy | 83.69% |
| Holdout Validation Accuracy | 79.85% |
| Kaggle Leaderboard Accuracy | 75.36% |

### Confusion Matrix

| Actual / Predicted | Did Not Survive | Survived |
|--------------------|----------------:|---------:|
| Did Not Survive | 131 | 25 |
| Survived | 29 | 83 |

The selected model correctly classified 214 out of 268 passengers in the holdout validation set.

After model selection, the Random Forest classifier was retrained on all 891 labeled observations to generate survival predictions for the 418 passengers in the Kaggle test dataset.

The final submission achieved a Kaggle leaderboard score of **0.75358**.

## Key Findings

- Female passengers exhibited higher observed survival rates across all three passenger classes.
- Random Forest achieved higher cross-validation accuracy than Logistic Regression across the tested configurations.
- SMOTE did not improve Logistic Regression accuracy in the tested configurations.
- The selected Random Forest model outperformed the rule-based baseline by approximately 1.35 percentage points in cross-validation.
- The difference between holdout accuracy and Kaggle leaderboard accuracy highlights the importance of evaluating model generalization on unseen data.

## Limitations and Future Improvements

- The relatively small dataset introduces uncertainty in model performance estimates.
- Passengers traveling together may share characteristics and survival outcomes, potentially affecting the independence of observations.
- Future research could explore group-based cross-validation, additional feature engineering, and alternative ensemble learning methods.

## Technologies Used

| Technology | Application |
|------------|-------------|
| Python | Programming |
| Pandas | Data manipulation and preprocessing |
| NumPy | Numerical computation |
| Matplotlib | Data visualization |
| Scikit-learn | Machine learning and model evaluation |
| Imbalanced-learn | SMOTE oversampling |
| Jupyter Notebook | Interactive analysis and documentation |

## Project Structure

```text
Titanic-Survival-Prediction/
├── data/
│   ├── titanic_train.csv
│   └── titanic_test.csv
├── Titanic_Survival_Prediction.ipynb
├── README.md
└── requirements.txt
```

## Acknowledgments

- Dataset provided by the [Kaggle Titanic Competition](https://www.kaggle.com/competitions/titanic).

## Author

**Zihui (Angelina) Lin**  
Applied and Computational Mathematics  
University of Southern California

[GitHub](https://github.com/angelinalin04)
