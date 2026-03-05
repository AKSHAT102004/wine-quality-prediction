import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


REQUIRED_COLUMNS = {
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
    "quality",
}


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Download winequality-red.csv or winequality-white.csv first."
        )

    # UCI files are usually semicolon-separated.
    df = pd.read_csv(path, sep=";")
    if "quality" not in df.columns:
        # Fallback in case dataset uses commas instead.
        df = pd.read_csv(path)

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            "Unexpected columns in dataset. Missing required columns: "
            + ", ".join(sorted(missing))
        )

    return df


def basic_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()

    cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    # Fill numeric nulls with median values.
    numeric_cols = cleaned.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if cleaned[col].isna().any():
            cleaned[col] = cleaned[col].fillna(cleaned[col].median())

    return cleaned


def run_eda(df: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\nDataset shape:", df.shape)
    print("\nData types:\n", df.dtypes)
    print("\nSummary statistics:\n", df.describe())
    print("\nMissing values:\n", df.isna().sum())

    corr = df.corr(numeric_only=True)
    quality_corr = corr["quality"].sort_values(ascending=False)
    print("\nCorrelation with quality:\n", quality_corr)

    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, cmap="coolwarm", linewidths=0.5)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(output_dir / "correlation_heatmap.png", dpi=150)
    plt.close()

    plt.figure(figsize=(7, 4))
    sns.histplot(df["quality"], bins=10, kde=True)
    plt.title("Wine Quality Distribution")
    plt.tight_layout()
    plt.savefig(output_dir / "quality_distribution.png", dpi=150)
    plt.close()


def evaluate_models(df: pd.DataFrame) -> None:
    X = df.drop(columns=["quality"])
    y = df["quality"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            random_state=42,
            n_jobs=-1,
        ),
    }

    print("\nModel performance:")
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        rmse = mean_squared_error(y_test, preds, squared=False)
        r2 = r2_score(y_test, preds)

        print(f"- {name}: RMSE = {rmse:.4f}, R^2 = {r2:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Wine Quality Prediction: EDA + Regression")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/winequality-red.csv"),
        help="Path to wine quality CSV file",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("outputs"),
        help="Directory to save EDA plots",
    )
    args = parser.parse_args()

    df = load_dataset(args.data)
    df = basic_cleaning(df)
    run_eda(df, args.out)
    evaluate_models(df)

    print(f"\nEDA plots saved to: {args.out.resolve()}")


if __name__ == "__main__":
    main()
