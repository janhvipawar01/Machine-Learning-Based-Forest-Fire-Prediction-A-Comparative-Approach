"""Train, tune and compare ML classifiers for forest fire occurrence prediction.

Pipeline: load -> clean -> stratified train/test split -> baseline comparison
(test accuracy + K-fold CV) -> grid-search hyperparameter tuning -> save best model.

Usage:
    python src/train.py
    python src/train.py --data data/Forest_fire.csv --folds 5
"""
import argparse
import json
import warnings
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

TARGET = "Fire_Occurrence"
ROOT = Path(__file__).resolve().parents[1]

# name -> (estimator, hyperparameter grid for GridSearchCV)
MODELS = {
    "Logistic Regression": (
        LogisticRegression(max_iter=1000),
        {"model__C": [0.1, 1, 10, 100]},
    ),
    "Random Forest": (
        RandomForestClassifier(random_state=10),
        {"model__n_estimators": [50, 100, 200], "model__max_depth": [None, 3, 5]},
    ),
    "K-Nearest Neighbors": (
        KNeighborsClassifier(),
        {"model__n_neighbors": [3, 5, 7], "model__weights": ["uniform", "distance"]},
    ),
    "Support Vector Classifier": (
        SVC(probability=True, random_state=10),
        {"model__C": [0.1, 1, 10], "model__kernel": ["linear", "rbf"]},
    ),
    "Gaussian Naive Bayes": (
        GaussianNB(),
        {"model__var_smoothing": [1e-9, 1e-8, 1e-7]},
    ),
    "Decision Tree": (
        DecisionTreeClassifier(random_state=10),
        {"model__max_depth": [None, 3, 5], "model__min_samples_split": [2, 4]},
    ),
}


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"Loaded {df.shape[0]} rows, {df.shape[1]} columns from {path.name}")
    df = df.drop_duplicates().dropna()
    print(f"After removing duplicates / missing values: {df.shape[0]} rows")
    return df


def scores(y_true, y_pred) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def main(args):
    df = load_data(args.data)
    X, y = df.drop(TARGET, axis=1), df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=10, stratify=y
    )
    print(f"Train: {X_train.shape}  Test: {X_test.shape}\n")

    cv = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=10)
    results, best = [], {"cv": -1}

    for name, (estimator, grid) in MODELS.items():
        pipe = Pipeline([("scaler", StandardScaler()), ("model", estimator)])

        # 1) baseline: default hyperparameters
        pipe.fit(X_train, y_train)
        base_test = accuracy_score(y_test, pipe.predict(X_test))
        base_cv = cross_val_score(pipe, X_train, y_train, cv=cv).mean()

        # 2) hyperparameter tuning (grid search with K-fold CV)
        search = GridSearchCV(pipe, grid, cv=cv, scoring="accuracy")
        search.fit(X_train, y_train)
        tuned = scores(y_test, search.predict(X_test))

        results.append({
            "model": name,
            "baseline_test_acc": round(base_test, 4),
            "baseline_cv_acc": round(base_cv, 4),
            "tuned_cv_acc": round(search.best_score_, 4),
            "tuned_test_acc": round(tuned["accuracy"], 4),
            "precision": round(tuned["precision"], 4),
            "recall": round(tuned["recall"], 4),
            "f1": round(tuned["f1"], 4),
            "best_params": {k.replace("model__", ""): v for k, v in search.best_params_.items()},
        })
        print(f"{name:<28} baseline test {base_test:.2%} | CV {base_cv:.2%} "
              f"| tuned CV {search.best_score_:.2%} | tuned test {tuned['accuracy']:.2%}")

        if search.best_score_ > best["cv"]:
            best = {"cv": search.best_score_, "name": name, "estimator": search.best_estimator_}

    print(f"\nBest model (by tuned CV accuracy): {best['name']} ({best['cv']:.2%})")

    out_dir = ROOT / "models"
    out_dir.mkdir(exist_ok=True)
    joblib.dump(best["estimator"], out_dir / "forest_fire.pkl")
    (out_dir / "metrics.json").write_text(
        json.dumps({"best_model": best["name"], "results": results}, indent=2)
    )
    print(f"Saved model   -> {out_dir / 'forest_fire.pkl'}")
    print(f"Saved metrics -> {out_dir / 'metrics.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train forest fire prediction models")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "Forest_fire.csv")
    parser.add_argument("--folds", type=int, default=5, help="K for stratified K-fold CV")
    main(parser.parse_args())
