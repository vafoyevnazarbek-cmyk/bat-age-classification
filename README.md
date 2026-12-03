# Predicting Adult vs. Juvenile Big Brown Bats (*Eptesicus fuscus*)

Coursework 1 for **6COSC017C Machine Learning and Data Analytics**. An end-to-end supervised-learning project:
EDA, preprocessing, four tuned classifiers, evaluation, and an interactive multi-page Streamlit app.

**Live app:** https://bat-age-classification-machine-learning.streamlit.app/

## Problem
Can the age class (adult / juvenile) of a captured bat be predicted from body measurements and capture context?
Juvenile share is an indicator of population recruitment after white-nose syndrome. The target is imbalanced
(about 21% juveniles), so models are compared with precision, recall, F1, ROC-AUC and PR-AUC.

## Data
Simonis, M., Hartzler, L., Johnson, J., Turner, G., Scafini, M. and Rúa, M. (2022) *Big brown bat (Eptesicus fuscus)
capture records before and after white-nose syndrome* [Dataset]. Dryad. https://doi.org/10.5061/dryad.ngf1vhhvv

The CSV (`data/SIMONIS_et_al_BigBrownBatData_Dryad.csv`, 30,496 rows x 18 columns) is included for reproducibility.
Check the licence on the Dryad page before reusing it. The data are not from Kaggle.

## Repository layout
```
streamlit_app.py                       Home page of the Streamlit app
pages/                                 Data exploration, preprocessing, training, evaluation, predict, dashboard
src/bat_pipeline.py                    Cleaning, feature engineering, split, pipelines, metrics (shared code)
src/app_utils.py                       Streamlit caching / session helpers
ML_CW1_bat_age_classification.ipynb    Full reproducible notebook (EDA -> models -> evaluation)
models/                                Best model (joblib) and final test metrics saved by the notebook
data/                                  Dataset
tests/                                 pytest unit and app smoke tests
requirements.txt                       Pinned runtime dependencies (Python 3.12)
Dockerfile, docker-compose.yml         Containerised app
LICENSE                                MIT
```


## Method summary
| Step | Choice |
|---|---|
| Cleaning | remove 461 exact duplicates and 39 physically implausible mass / forearm values |
| Features | mass/forearm ratio, body-condition index, day of year (+ sin/cos), sex, state (one-hot) |
| Leakage control | `repstat` excluded (juveniles are never pregnant/lactating); tested as a sensitivity check |
| Split | stratified 60 / 20 / 20 train / validation / test, `random_state=42` |
| Models | Logistic Regression, Decision Tree, Random Forest, XGBoost (class imbalance handled by class weights) |
| Tuning | `GridSearchCV`, 3-fold `StratifiedKFold`, scoring = F1, training set only |
| Selection | highest validation F1 (ties broken by PR-AUC); test set used once |


## Licence
MIT (see `LICENSE`). The dataset has its own licence on Dryad.
