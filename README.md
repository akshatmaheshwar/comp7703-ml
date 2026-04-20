# COMP4702 — Machine Learning Assignment

Applied machine learning on the **TTSWING** dataset — a table tennis swing sensor dataset — to classify player age groups using accelerometer and gyroscope readings. Built for COMP4702/7703 at UQ.

## Task

Predict a player's **age group** from wrist-worn IMU sensor data captured during table tennis swings. Features used: mean accelerometer (ax, ay, az) and gyroscope (gx, gy, gz) readings per swing.

## Models Implemented

| File | Model | Notes |
|------|-------|-------|
| `dt_age.py` | Decision Tree | With learning curve and tree visualisation |
| `knn_age.py` | K-Nearest Neighbours | With k tuning and confusion matrix |
| `rf_age.py` | Random Forest | Ensemble method, feature importance plot |
| `smote.py` | SMOTE oversampling | Handles class imbalance before classification |

## Key Techniques

- Data preprocessing — label encoding, standard scaling, removing unknown labels
- Train/test split with stratification
- SMOTE (Synthetic Minority Oversampling) for class imbalance
- Evaluation — accuracy, confusion matrix, classification report
- Visualisation — learning curves, decision tree plots, confusion matrix heatmaps

## Dataset

`dataset.csv` — TTSWING sensor dataset with accelerometer and gyroscope readings from table tennis swings, labelled with player age, gender, experience, and grip style.

## Setup

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn
python src/dt_age.py
```
