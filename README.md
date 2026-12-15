# 🔥 WildfireSense

### Forecasting forest fires with machine learning, before the first spark spreads

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Academic%20Project-lightgrey)

**WildfireSense** is a machine learning project that predicts whether a forest fire is likely to occur from environmental conditions such as oxygen level, temperature and humidity. It compares six classification algorithms, tunes them with K-fold cross-validation and grid search, and picks the best performer for prediction.

It began as a B.E. major project at Terna Engineering College (University of Mumbai, 2022-23) and led to a research paper, *"Machine Learning Based Forest Fire Prediction: A Comparative Approach"*.

---

## Why this project?

Wildfires destroy forests, threaten wildlife and communities, and worsen climate change. Most existing work depends on satellite imagery. WildfireSense takes a lighter approach: it uses meteorological and environmental parameters, so it can run on low-memory machines and give instant predictions.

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

![WildfireSense methodology flowchart](docs/images/flowchart.jpg)

1. **Preprocessing:** remove duplicates and null values.
2. **Split:** stratified 80/20 train/test split.
3. **Baseline:** train every classifier with default parameters, then score it on the test set and with K-fold CV.
4. **Optimization:** run grid search over each model's hyperparameters, with features standardized in a pipeline.
5. **Selection:** save the model with the best tuned cross-validation accuracy.

## Results and analysis

All figures below come from the original project report and paper, which used the full datasets and 10-fold cross-validation. Values read off the charts are approximate (≈).

**Headline results**

| Dataset | Best model after K-fold | Best model after hyperparameter tuning |
|---|---|---|
| Dataset 1 (Forest Fire) | Random Forest, about 96% | **Support Vector Classifier, 96.88%** |
| Dataset 2 (Cortez-Morais) | Random Forest, 89.07% | **Random Forest, 90.24%** |

### 1. Training vs. test vs. K-fold accuracy

Comparing the three scores for each model shows how well it generalizes. A large gap between training and test accuracy points to overfitting.

**Dataset 1**

![Train, test and K-fold accuracy on Dataset 1](docs/images/d1_train_test_kfold.png)

- **Random Forest and Decision Tree fit the training data perfectly** (≈100%). The Decision Tree then falls to ≈88% on test data, a clear sign of overfitting.
- **Random Forest generalizes best.** Its test and K-fold accuracy stay close to ≈95-96%, so averaging many trees keeps most of the benefit and avoids most of the overfitting.
- **Logistic Regression, KNN and SVC show smaller gaps.** Their training scores are lower, but test and K-fold scores sit within a few points of them. SVC has the lowest K-fold score (≈91.5%) but is the most stable.
- K-fold scores are consistently closer to the training scores than the single test split is, which suggests the test split is slightly harder than average. This is why K-fold is the more reliable estimate.

**Dataset 2**

![Train, test and K-fold accuracy on Dataset 2](docs/images/d2_train_test_kfold.png)

- **Every model scores lower than on Dataset 1** (mostly ≈80-90%). Dataset 2 has many more features (weather, fire-weather indices, location) and a weaker link between inputs and fire occurrence, so it is a harder problem.
- **Random Forest is again the best** (≈89% test and K-fold).
- **Overfitting is stronger here.** Decision Tree goes from 100% training to ≈82% test, and KNN goes from ≈94% to ≈82%.
- **SVC is flat at ≈81-82% on all three measures.** It does not overfit, but it also does not learn more from the data. This shows that its default settings are a poor fit here and that tuning matters, as the next section shows.

### 2. Effect of hyperparameter tuning

**Dataset 1**

![K-fold vs. tuned accuracy on Dataset 1](docs/images/d1_kfold_vs_tuned.png)

- **Tuning helps the weakest models most.** SVC rises from ≈91.5% to **96.88%** and KNN from ≈92.5% to ≈96%, making SVC the best model.
- **Models that were already strong barely change.** Random Forest stays at ≈96%, and the Decision Tree slips slightly to 94.38%, which makes it the weakest tuned model.
- After tuning, the five models sit within about 2.5 points of each other (≈94-97%), so on this dataset the choice of model matters much less than making sure each one is tuned.

**Dataset 2**

![K-fold vs. tuned accuracy on Dataset 2](docs/images/d2_kfold_vs_tuned.png)

- **Tuning improves every model.** The tuned line sits above the K-fold line for all five classifiers.
- **The biggest gains are for SVC (≈81% to ≈88.6%) and KNN (≈81.5% to ≈87.6%).** These were the weakest under K-fold.
- **Random Forest stays on top** (89.07% to **90.24%**) and KNN is lowest after tuning (87.56%).
- The gap between the best and worst model shrinks from ≈8 points to ≈3 points, so tuning here is worth more than switching algorithms.

### 3. ROC curves

The closer a curve hugs the top-left corner, the better the model separates fire from no-fire cases. The dashed diagonal is random guessing (AUC = 0.5).

**Dataset 1**

![ROC curves on Dataset 1](docs/images/d1_roc_curve.png)

- Random Forest (AUC ≈1.00), Decision Tree (0.989), Logistic Regression (0.988) and SVC (0.986) are all close to perfect.
- KNN is the weakest (0.928). Its curve climbs more slowly, so it needs a higher false-positive rate to reach the same recall.

**Dataset 2**

![ROC curves on Dataset 2](docs/images/d2_roc_curve.png)

- The curves are further from the top-left corner and more step-like, so separation is weaker and the test set is smaller.
- Random Forest (0.926) and Decision Tree (0.920) lead, while Logistic Regression is lowest (0.890). The spread (≈0.04) is much narrower than the differences in accuracy.
- AUC values come from a single train/test split, so they can differ slightly from other tables in the report or from re-runs.

### 4. Comparison with published work

**Dataset 1**

![Validation against other researchers on Dataset 1](docs/images/d1_validation.png)

- At 96.88%, WildfireSense's SVC beats Extreme Learning Machine (85.42%), Logistic Regression (86.9%) and a tuned model from another study (91.2%), a margin of about 5.7 points over the next best.

**Dataset 2**

![Validation against other researchers on Dataset 2](docs/images/d2_validation.png)

- At 90.24%, Random Forest edges out Fuzzy Reasoning (89.8%) by less than half a point and beats Boosted Decision Tree (72%) by a wide margin.
- The gain here is small, so the honest reading is "competitive with the best published result", not "far ahead".

> These comparisons use accuracy figures reported in other papers, which used different data splits and preprocessing. Treat them as indicative, not as a strict benchmark.

> Re-running this repository on the small sample CSV will give different numbers. See the note under Datasets.

## Project structure

```
WildfireSense/
├── data/
│   └── Forest_fire.csv      # sample dataset
├── docs/images/             # figures used in this README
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
git clone https://github.com/janhvipawar01/WildfireSense.git
cd WildfireSense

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
