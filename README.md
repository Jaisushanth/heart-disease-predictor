https://www.kaggle.com/code/jaisushanth/heart-disease-prediction
# Heart Disease Predictor

Predicts whether a patient has heart disease from medical measurements.

**Notebook:** https://www.kaggle.com/code/jaisushanth/heart-disease-prediction
**Dataset:** Heart Disease Dataset (Kaggle)

## Results
- Removed 723 duplicate rows. Keeping them inflated Random Forest accuracy to 1.000 because the same patient appeared in both training and test data.
- 5-fold cross-validation: Logistic Regression 0.831 (±0.028), Random Forest 0.825 (±0.033)
- Logistic Regression was chosen for its slightly higher score, lower variance, and simplicity.
- Confusion matrix on the test split: 7 of 33 sick patients were missed.

## Run it
```
pip install scikit-learn pandas joblib
python predict.py
```
