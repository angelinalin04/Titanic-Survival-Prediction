# Titanic survival prediction across travel groups

Can a classifier predict survival for passengers whose ticket numbers it has never seen? Passengers sharing a ticket may also share fares, family ties and outcomes. Splitting by ticket keeps those groups together during training and evaluation.

**Random Forest achieved 84.4% accuracy and 0.913 ROC AUC on 179 held-out passengers.** Logistic regression came within one correct prediction of the forest. The small difference makes a simpler model a credible option.

The refitted Random Forest earned a Kaggle leaderboard score of **0.77511 (77.51% accuracy)**, 6.85 percentage points below its holdout accuracy.

[Explore the notebook](Titanic_Survival_Prediction.ipynb) · [Training code](train.py) · [Full metrics and settings](results/metrics.csv)

## Model comparison

The first column of scores is the mean across five development folds. All remaining scores come from the same held-out tickets. Higher is better except for Brier score, which measures squared probability error.

| Model | CV AUC | Holdout AUC | Accuracy | Precision | Recall | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Majority baseline | .500 | .500 | 61.5% | — | 0% | .237 |
| Logistic regression | .849 | .915 | 83.8% | 79.4% | 78.3% | .113 |
| Random Forest | .851 | .913 | 84.4% | 83.6% | 73.9% | .108 |
| XGBoost | .843 | .919 | 85.5% | 82.1% | 79.7% | .109 |

![ROC and calibration curves for the three classifiers](results/validation.png)

**Why keep Random Forest?** It had the highest cross-validation AUC on 712 development rows. XGBoost classified two more holdout passengers correctly, but changing the selection rule after seeing those outcomes would compromise the holdout. The forest missed 18 of 69 survivors and incorrectly flagged 10 of 110 non-survivors. Its higher precision came with lower recall.

## Method

1. Reserve one stratified group fold for evaluation. Use ticket numbers only to create splits.
2. Derive family size, title and cabin availability. Learn imputation, scaling and one-hot encoding inside each training fold.
3. Tune regularization, tree depth, leaf size or boosting rounds with grouped five-fold cross-validation. Use a 0.5 cutoff for class predictions. The baseline predicts the development survival rate and never predicts survival, so its precision is undefined and stored as zero.
4. Measure how much holdout AUC drops after shuffling each input ten times. Recorded sex and class produced the largest average drops. Correlated features such as title and sex can substitute for each other, so these values describe model reliance and cannot establish causes.
5. Refit the selected configuration on all 891 labeled rows and generate 418 predictions in Kaggle format. Kaggle evaluated the submitted predictions against hidden labels.

This is a single historical sample. A ticket may miss relatives who booked separately. Repeating the outer split would help assess how sensitive the ranking is to group assignment.

## Run locally

Use Python 3.12 from the repository root. If the CSVs are missing, follow [the data instructions](data/README.md).

```bash
python -m pip install -r requirements.txt
python train.py
```

Run the notebook from top to bottom for the complete analysis and figures. The script independently reproduces the model comparison, validation curves, importance table and Kaggle submission. To open the notebook locally, run `python -m jupyterlab` from this folder.

## Credits

The starting point was Guillaume Dreyer’s MATH 446 Spring 2026 Titanic lecture on feature engineering and classification. This project extends the exercise with ticket-level validation, a comparison with XGBoost, probability calibration plots and permutation importance. Data come from [Kaggle’s Titanic competition](https://www.kaggle.com/competitions/titanic/data). The original lecture notebook is excluded.
