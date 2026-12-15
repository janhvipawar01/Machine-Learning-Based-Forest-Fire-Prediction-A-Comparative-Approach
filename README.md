# 🔥 Forest Fire Prediction

### Forecasting forest fires with machine learning, before the first spark spreads

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Academic%20Project-lightgrey)

**Forest Fire Prediction** is a machine learning project that predicts whether a forest fire is likely to occur from environmental conditions such as oxygen level, temperature and humidity. It compares six classification algorithms, tunes them with K-fold cross-validation and grid search, and picks the best performer for prediction.

It began as a B.E. major project at Terna Engineering College (University of Mumbai, 2022-23) and led to a research paper, *"Machine Learning Based Forest Fire Prediction: A Comparative Approach"*.

---

## Why this project?

Wildfires destroy forests, threaten wildlife and communities, and worsen climate change. Most existing work depends on satellite imagery. EmberCast takes a lighter approach: it uses meteorological and environmental parameters, so it can run on low-memory machines and give instant predictions.

## Features

- Data cleaning: duplicate removal and missing-value handling
- Comparison of **6 classifiers**: Logistic Regression, Random Forest, K-Nearest Neighbors, Support Vector Classifier, Gaussian Naive Bayes and Decision Tree
- **Stratified K-fold cross-validation** to get more reliable accuracy estimates
- **Grid-search hyperparameter tuning** for every model
- Evaluation with accuracy, precision, recall and F1-score
- Automatic saving of the best model, plus a command-line tool for single predictions

## Datasets

| Dataset | Source | Features | Target |
|---|---|---|---|
| **Dataset 1: Forest Fire** | [Kaggle](https://www.kaggle.com/datasets/pradeeppanditi/forest-fire-prediction) | Oxygen, Temperature (°F), Humidity | `Fire_Occurrence` (0 / 1) |
| **Dataset 2: Cortez-Morais** | [UCI Forest Fires](https://archive.ics.uci.edu/ml/datasets/forest+fires) | X, Y, month, day, FFMC, DMC, DC, ISI, temp, RH, wind, rain, area | `Fire_Occurrence` (0 / 1), derived from burned area |

> ⚠️ **Note on the included data:** `data/Forest_fire.csv` is a small sample (73 rows, 39 after removing duplicates). It is enough to run the pipeline end to end, but the test set has only 8 rows, so accuracy on this file can look perfect without meaning much. For meaningful results, replace it with the full dataset from the links above (keep the same column names).

## Methodology

```
Raw dataset → Data preprocessing → Train / test split → K-fold cross-validation
            → Hyperparameter tuning (grid search) → Best model → Prediction
```

1. **Preprocessing:** remove duplicates and null values.
2. **Split:** stratified 80/20 train/test split.
3. **Baseline:** train every classifier with default parameters, then score it on the test set and with K-fold CV.
4. **Optimization:** run grid search over each model's hyperparameters, with features standardized in a pipeline.
5. **Selection:** save the model with the best tuned cross-validation accuracy.

## Results from the project report

These numbers come from the full datasets used in the original project report and paper:

| Dataset | Best model after K-fold | Best model after hyperparameter tuning |
|---|---|---|
| Dataset 1 (Forest Fire) | Random Forest, about 96% | **Support Vector Classifier, 96.88%** |
| Dataset 2 (Cortez-Morais) | Random Forest, 89.07% | **Random Forest, 90.24%** |

Dataset 1 (Forest Fire) also gave a ROC-AUC of 0.99 for Logistic Regression and the Support Vector Classifier.

In the report's comparison with other published approaches, EmberCast reached 96.88% on Dataset 1, against 85.42% for Extreme Learning Machine and 86.9% for Logistic Regression. On Dataset 2 it reached 90.24%, against 89.8% for Fuzzy Reasoning and 72% for Boosted Decision Tree.

Re-running this repository on the small sample CSV will give different numbers. See the note under Datasets.

## Project structure

```
EmberCast/
├── data/
│   └── Forest_fire.csv      # sample dataset
├── models/                  # trained model and metrics are saved here
├── src/
│   ├── train.py             # compare, tune and save the best model
│   └── predict.py           # predict from the command line
├── requirements.txt
├── LICENSE
└── README.md
```

## Getting started

```bash
# 1. Clone the repository
git clone https://github.com/janhvipawar01/EmberCast.git
cd EmberCast

# 2. (Optional) create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Train, tune and compare the models
python src/train.py

# 5. Predict for a new observation
python src/predict.py --oxygen 40 --temperature 45 --humidity 20
```

Example output:

```
Prediction : FIRE LIKELY
Fire probability: 99.5%
```

Training also writes `models/forest_fire.pkl` (the best model) and `models/metrics.json` (scores and best parameters for every classifier).

## Tech stack

Python · scikit-learn · pandas · NumPy · joblib

## Future scope

- Live, on-site prediction using satellite images
- A GUI or web app for non-technical users
- More input features such as terrain, soil type and vegetation
- Faster, more accurate models

## Publication

Janhvi Pawar, Disha Shetty, Aparna Ajith, Sakshi Jadhav and Rohini Patil, *"Machine Learning Based Forest Fire Prediction: A Comparative Approach"*.

## Team

Developed at **Terna Engineering College, Navi Mumbai** (University of Mumbai), Department of Computer Engineering, 2022-23.

- Janhvi Pawar
- Disha Shetty
- Aparna Ajith
- Sakshi Jadhav

**Guide:** Dr. Rohini Patil

## License

Released under the [MIT License](LICENSE).
