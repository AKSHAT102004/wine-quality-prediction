# Wine Quality Prediction (Beginner: ML + EDA)

This project predicts wine `quality` using chemical features.

## What this covers
- Data loading with Pandas
- Basic data cleaning
- Exploratory Data Analysis (EDA)
- Regression modeling with:
  - Linear Regression
  - Random Forest Regressor
- Evaluation using RMSE and R²

## 1) Setup
Install dependencies:

```powershell
pip install pandas numpy scikit-learn matplotlib seaborn
```

## 2) Dataset
Use the Wine Quality dataset (UCI):
- Red wine CSV: https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv
- White wine CSV: https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-white.csv

Create a `data` folder and place one file there:
- `data/winequality-red.csv` (default expected path)

## 3) Run
```powershell
python wine_quality_prediction.py --data data/winequality-red.csv --out outputs
```

## Output
- Console:
  - dataset summary
  - correlation with quality
  - RMSE / R² for both models
- Saved plots in `outputs/`:
  - `correlation_heatmap.png`
  - `quality_distribution.png`

## Notes
- The script expects the standard wine-quality columns and `quality` as target.
- It removes duplicates and fills numeric missing values with medians.
