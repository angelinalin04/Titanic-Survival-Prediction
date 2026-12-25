# Predicting survival on the Titanic

[Open the complete notebook](Titanic_Survival_Prediction.ipynb)

Can passenger characteristics help predict who survived the Titanic? This project compares a group-based rule with logistic regression and random forests using 891 labeled passengers. The selected model generated predictions for 418 additional passengers.

| Evaluation | Accuracy |
|---|---:|
| Repeated three-fold cross-validation | 83.69% |
| Held-out passengers (214 of 268) | 79.85% |
| Kaggle leaderboard | 75.36% |

## Model selection

The analysis reserves 30% of labeled passengers for evaluation. Each candidate uses the same 15 validation folds on the remaining 623 passengers. Preprocessing includes title-based age imputation, log fares and one-hot encoding. The notebook also evaluates PCA, SMOTE and class weighting.

A balanced random forest with 200 trees and maximum depth 5 led the comparison by only 0.06 percentage points over the runner-up. The holdout included 29 missed survivors and 25 false positives. Passengers traveling together could appear on both sides of the random split, so these results may be optimistic for new groups.

## Run locally

The notebook reads the original passenger records from the [data folder](data/README.md). It extracts titles from passenger names and deck letters from cabin numbers. If the two CSV files are missing, follow the linked instructions before running the notebook.

Use Python 3.12 and run the following commands from the project folder.

```bash
python -m pip install -r requirements.txt
python -m jupyterlab
```

Open the notebook and select Run All. It writes 418 predictions to `submission.csv`.

## Credits

Data from the [Kaggle Titanic competition](https://www.kaggle.com/competitions/titanic/data). Feature preparation and classification methods adapted with permission from Guillaume Dreyer’s MATH 446 Lecture 8, Spring 2026.
