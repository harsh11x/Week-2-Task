# Week 2 Task: Supervised Machine Learning Models

AI Pioneers Internship (Machine Learning), Yuva Intern.

Trains and compares Linear/Logistic Regression, Decision Tree, Random Forest and K-Nearest Neighbors with Scikit-learn on one regression and one classification dataset.

## Datasets (bundled with scikit-learn)
- **Regression:** Diabetes (442 samples, 10 features)
- **Classification:** Breast Cancer Wisconsin (569 samples, 30 features)

## Metrics
- Regression: MAE, RMSE, R2, 5-fold CV R2
- Classification: Accuracy, Precision, Recall, F1, 5-fold CV accuracy

## Results (20% test set, random_state=42)

| Regression | MAE | RMSE | R2 |
|---|---|---|---|
| Linear Regression | 42.79 | 53.85 | 0.453 |
| Decision Tree | 47.05 | 59.74 | 0.326 |
| Random Forest | 44.28 | 54.46 | 0.440 |
| KNN | 42.78 | 54.49 | 0.440 |

| Classification | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.982 | 0.986 | 0.986 | 0.986 |
| Decision Tree | 0.939 | 0.958 | 0.944 | 0.951 |
| Random Forest | 0.956 | 0.959 | 0.972 | 0.966 |
| KNN | 0.974 | 0.960 | 1.000 | 0.980 |

Best regression model: Linear Regression. Best classifier: Logistic Regression.

## Files
- `supervised_models.py` : full training and evaluation script
- `regression_results.csv`, `classification_results.csv` : metric tables
- `*.png` : comparison chart, confusion matrix, feature importance, actual vs predicted
- `Week2_Report.docx` : written report

## Run
```bash
pip install scikit-learn pandas numpy matplotlib
python supervised_models.py
```
