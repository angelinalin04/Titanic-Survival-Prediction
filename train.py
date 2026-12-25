"""Compare survival models while keeping shared tickets together."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.calibration import CalibrationDisplay
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, precision_score,
                             recall_score, roc_auc_score, RocCurveDisplay)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
SEED = 42


def features(df):
    x = df[["Sex", "Pclass", "Age", "Fare", "Embarked"]].copy()
    x["FamilySize"] = df.SibSp + df.Parch + 1
    x["CabinRecorded"] = df.Cabin.notna().astype(int)
    x["Title"] = df.Name.str.extract(r",\s*([^.]+)\.", expand=False).replace(
        {"Mme": "Mrs", "Mlle": "Miss", "Ms": "Miss"})
    x["Title"] = x.Title.where(x.Title.isin(["Mr", "Mrs", "Miss", "Master"]), "Other")
    return x


def pipeline(model):
    numeric = make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                            StandardScaler())
    categorical = make_pipeline(SimpleImputer(strategy="most_frequent"),
                                OneHotEncoder(handle_unknown="ignore"))
    prep = ColumnTransformer([
        ("num", numeric, ["Age", "Fare", "FamilySize", "CabinRecorded"]),
        ("cat", categorical, ["Sex", "Embarked", "Pclass", "Title"])])
    return make_pipeline(prep, model)


def folds(seed):
    return StratifiedGroupKFold(5, shuffle=True, random_state=seed)


def run():
    train = pd.read_csv(ROOT / "data/titanic_train.csv")
    test = pd.read_csv(ROOT / "data/titanic_test.csv")
    assert len(train) == 891 and len(test) == 418
    assert pd.concat([train, test]).PassengerId.is_unique
    x, y, tickets = features(train), train.Survived, train.Ticket
    a, b = next(folds(SEED).split(x, y, tickets))
    assert not set(tickets.iloc[a]).intersection(tickets.iloc[b])
    print("Development / holdout:", len(a), len(b))
    models = {
        "Majority": (DummyClassifier(strategy="prior"), {}),
        "Logistic": (LogisticRegression(max_iter=1000), {"C": [.1, 1, 10]}),
        "Forest": (RandomForestClassifier(n_estimators=150, random_state=SEED),
                   {"min_samples_leaf": [2, 6], "max_depth": [5, None]}),
        "XGBoost": (XGBClassifier(random_state=SEED, n_jobs=1, learning_rate=.06),
                    {"max_depth": [2, 4], "n_estimators": [60, 140]})}
    fitted, records = {}, {}
    for name, (model, grid) in models.items():
        params = {type(model).__name__.lower() + "__" + k: v for k, v in grid.items()}
        search = GridSearchCV(pipeline(model), params, cv=folds(7),
                              scoring="roc_auc", error_score="raise")
        search.fit(x.iloc[a], y.iloc[a], groups=tickets.iloc[a])
        fitted[name] = search.best_estimator_
        records[name] = {"CV_AUC": search.best_score_, "parameters": str(search.best_params_)}
    winner = max(records, key=lambda k: records[k]["CV_AUC"])
    print("Selected by development CV:", winner)
    truth = y.iloc[b]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    for name, estimator in fitted.items():
        prob = estimator.predict_proba(x.iloc[b])[:, 1]
        pred = prob >= .5
        records[name].update(AUC=roc_auc_score(truth, prob),
                             Accuracy=accuracy_score(truth, pred),
                             Precision=precision_score(truth, pred, zero_division=0),
                             Recall=recall_score(truth, pred),
                             Brier=brier_score_loss(truth, prob))
        if name != "Majority":
            RocCurveDisplay.from_predictions(truth, prob, name=name, ax=axes[0])
            CalibrationDisplay.from_predictions(truth, prob, name=name, ax=axes[1],
                                                n_bins=5, strategy="quantile",
                                                ref_line=name == "Logistic")
    axes[0].plot([0, 1], [0, 1], "--", color="gray")
    axes[0].set_title("Survivor ranking")
    axes[1].set_title("Calibration by predicted risk")
    fig.savefig(OUT / "validation.png", dpi=150)
    plt.close(fig)
    scores = pd.DataFrame(records).T
    scores.to_csv(OUT / "metrics.csv")
    print(scores.drop(columns="parameters").astype(float).round(4))
    best = fitted[winner]
    imp = permutation_importance(best, x.iloc[b], truth, scoring="roc_auc",
                                 n_repeats=10, random_state=SEED)
    table = pd.DataFrame({"AUC_drop": imp.importances_mean,
                          "SD": imp.importances_std}, index=x.columns).sort_values(
                              "AUC_drop", ascending=False)
    print(table.round(4))
    table.to_csv(OUT / "importance.csv")
    best.fit(x, y)
    submission = test[["PassengerId"]].copy()
    submission["Survived"] = best.predict(features(test)).astype(int)
    assert submission.Survived.isin([0, 1]).all()
    submission.to_csv(OUT / "submission.csv", index=False)


if __name__ == "__main__":
    run()
