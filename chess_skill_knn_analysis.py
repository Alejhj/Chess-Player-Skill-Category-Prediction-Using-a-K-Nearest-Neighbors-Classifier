from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from joblib import dump
from sklearn.dummy import DummyClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


RANDOM_STATE = 20260725
CATEGORY_ORDER = ["C1", "C2", "C3", "C4", "C5"]
TARGET = "Elo Category"
FEATURES = [
    "Total Rapid Games Played (Last 90 Days)",
    "Win Percentage",
    "Draw Percentage",
    "Accuracy Percentage",
]
REQUIRED_COLUMNS = ["Username", TARGET, *FEATURES]

# These aliases allow the script to read the user's original column headings as well as the cleaned final headings.
COLUMN_ALIASES = {
    "username": "Username",
    "elo category": "Elo Category",
    "elo_category": "Elo Category",
    "total rapid games played": "Total Rapid Games Played (Last 90 Days)",
    "total rapid games played (last 90 days)": "Total Rapid Games Played (Last 90 Days)",
    "win percentage": "Win Percentage",
    "draw percentage": "Draw Percentage",
    "accuracy": "Accuracy Percentage",
    "accuracy percentage": "Accuracy Percentage",
}

def _normalise_header(value: str) -> str:
    key = " ".join(value.strip().split()).lower()
    return COLUMN_ALIASES.get(key, value.strip())


def load_dataset(path: Path) -> pd.DataFrame:
    
    if not path.exists():
        raise FileNotFoundError(f"Input dataset was not found: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        try:
            raw_header = next(reader)
        except StopIteration as exc:
            raise ValueError("The CSV file is empty.") from exc

        header = [_normalise_header(cell) for cell in raw_header]
        while header and not header[-1]:
            header.pop()

        records: list[list[str]] = []
        for line_number, row in enumerate(reader, start=2):
            row = [cell.strip() for cell in row]
            while row and row[-1] == "":
                row.pop()
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(
                    f"Line {line_number} has {len(row)} values, but {len(header)} were expected."
                )
            records.append(row)

    df = pd.DataFrame(records, columns=header)
    return df


def validate_and_clean_dataset(df: pd.DataFrame) -> pd.DataFrame:

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    cleaned = df[REQUIRED_COLUMNS].copy()
    cleaned["Username"] = cleaned["Username"].astype(str).str.strip()
    cleaned[TARGET] = cleaned[TARGET].astype(str).str.strip().str.upper()

    for column in FEATURES:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    if cleaned[REQUIRED_COLUMNS].isna().any().any():
        problem_counts = cleaned[REQUIRED_COLUMNS].isna().sum()
        problem_counts = problem_counts[problem_counts > 0].to_dict()
        raise ValueError(f"Missing or non-numeric required values were found: {problem_counts}")

    if (cleaned["Username"] == "").any():
        raise ValueError("One or more usernames are blank.")
    if cleaned["Username"].duplicated().any():
        duplicates = cleaned.loc[cleaned["Username"].duplicated(), "Username"].tolist()
        raise ValueError(f"Duplicate usernames were found: {duplicates}")

    unexpected_categories = sorted(set(cleaned[TARGET]) - set(CATEGORY_ORDER))
    if unexpected_categories:
        raise ValueError(f"Unexpected Elo categories were found: {unexpected_categories}")

    if (cleaned["Total Rapid Games Played (Last 90 Days)"] <= 0).any():
        raise ValueError("Total rapid games must be greater than zero.")

    for percentage_column in ["Win Percentage", "Draw Percentage", "Accuracy Percentage"]:
        if not cleaned[percentage_column].between(0, 100).all():
            raise ValueError(f"{percentage_column} must contain values from 0 through 100.")

    if ((cleaned["Win Percentage"] + cleaned["Draw Percentage"]) > 100.0001).any():
        raise ValueError("Win Percentage plus Draw Percentage cannot exceed 100.")

    cleaned["Loss Percentage (Derived)"] = (
        100 - cleaned["Win Percentage"] - cleaned["Draw Percentage"]
    )
    return cleaned

def make_knn_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier()),
        ]
    )


def save_bar_chart(
    index: Iterable[str], values: Iterable[float], title: str, ylabel: str, output_path: Path
) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.bar(list(index), list(values))
    ax.set_title(title)
    ax.set_xlabel("Elo Category")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=240)
    plt.close(fig)


def create_visuals(
    df: pd.DataFrame,
    y_test: pd.Series,
    y_pred: pd.Series,
    model_results: pd.DataFrame,
    output_dir: Path,
) -> None:
    counts = df[TARGET].value_counts().reindex(CATEGORY_ORDER)
    save_bar_chart(
        counts.index,
        counts.values,
        "Player Count by Elo Category",
        "Number of Players",
        output_dir / "category_distribution.png",
    )

    accuracy_means = df.groupby(TARGET)["Accuracy Percentage"].mean().reindex(CATEGORY_ORDER)
    save_bar_chart(
        accuracy_means.index,
        accuracy_means.values,
        "Mean Accuracy Percentage by Elo Category",
        "Accuracy Percentage",
        output_dir / "average_accuracy_by_category.png",
    )

    games_medians = (
        df.groupby(TARGET)["Total Rapid Games Played (Last 90 Days)"]
        .median()
        .reindex(CATEGORY_ORDER)
    )
    save_bar_chart(
        games_medians.index,
        games_medians.values,
        "Median Rapid Games Played in the Previous 90 Days",
        "Median Games",
        output_dir / "median_games_by_category.png",
    )

    outcome_means = (
        df.groupby(TARGET)[["Win Percentage", "Draw Percentage"]]
        .mean()
        .reindex(CATEGORY_ORDER)
    )
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    x = range(len(CATEGORY_ORDER))
    width = 0.36
    ax.bar([i - width / 2 for i in x], outcome_means["Win Percentage"], width, label="Win")
    ax.bar([i + width / 2 for i in x], outcome_means["Draw Percentage"], width, label="Draw")
    ax.set_xticks(list(x), CATEGORY_ORDER)
    ax.set_title("Mean Win and Draw Percentages by Elo Category")
    ax.set_xlabel("Elo Category")
    ax.set_ylabel("Percentage")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "win_draw_by_category.png", dpi=240)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.9))
    data = [
        df.loc[df[TARGET] == category, "Accuracy Percentage"].values
        for category in CATEGORY_ORDER
    ]
    ax.boxplot(data, tick_labels=CATEGORY_ORDER, showmeans=True)
    ax.set_title("Distribution of Accuracy Percentage by Elo Category")
    ax.set_xlabel("Elo Category")
    ax.set_ylabel("Accuracy Percentage")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "accuracy_boxplot.png", dpi=240)
    plt.close(fig)

    corr = df[FEATURES].corr()
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    image = ax.imshow(corr.values, vmin=-1, vmax=1)
    ax.set_xticks(range(len(FEATURES)), ["90-day games", "Win %", "Draw %", "Accuracy %"], rotation=30, ha="right")
    ax.set_yticks(range(len(FEATURES)), ["90-day games", "Win %", "Draw %", "Accuracy %"])
    for row in range(len(FEATURES)):
        for column in range(len(FEATURES)):
            ax.text(column, row, f"{corr.iloc[row, column]:.2f}", ha="center", va="center")
    ax.set_title("Feature Correlation Matrix")
    fig.colorbar(image, ax=ax, shrink=0.82)
    fig.tight_layout()
    fig.savefig(output_dir / "feature_correlation.png", dpi=240)
    plt.close(fig)

    labels = CATEGORY_ORDER
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(5.7, 4.8))
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(
        ax=ax, colorbar=False, values_format="d"
    )
    ax.set_title("KNN Confusion Matrix on the 20% Test Set")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=240)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    x = range(len(model_results))
    width = 0.36
    ax.bar(
        [i - width / 2 for i in x],
        model_results["Accuracy"],
        width,
        label="Accuracy",
    )
    ax.bar(
        [i + width / 2 for i in x],
        model_results["Macro F1"],
        width,
        label="Macro F1",
    )
    ax.set_xticks(list(x), model_results["Model"], rotation=12, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("KNN Performance Compared with Baselines")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "model_comparison.png", dpi=240)
    plt.close(fig)


def main(input_csv: str, output_dir: str) -> None:
    input_path = Path(input_csv)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    raw_df = load_dataset(input_path)
    df = validate_and_clean_dataset(raw_df)

    #clean copy containing only the 6 requested project columns.
    df[REQUIRED_COLUMNS].to_csv(output_path / "cleaned_dataset.csv", index=False)

    X = df[FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    parameter_grid = {
        "knn__n_neighbors": list(range(3, 22, 2)),
        "knn__weights": ["uniform", "distance"],
        "knn__metric": ["euclidean", "manhattan"],
    }

    search = GridSearchCV(
        estimator=make_knn_pipeline(),
        param_grid=parameter_grid,
        scoring="f1_macro",
        cv=inner_cv,
        n_jobs=-1,
        return_train_score=True,
    )
    search.fit(X_train, y_train)
    model = search.best_estimator_
    y_pred = model.predict(X_test)

    result_rows: list[dict[str, float | str]] = []
    evaluated_models = [
        ("Tuned KNN", model),
        ("Majority baseline", DummyClassifier(strategy="most_frequent")),
        (
            "Stratified random baseline",
            DummyClassifier(strategy="stratified", random_state=RANDOM_STATE),
        ),
    ]
    for model_name, estimator in evaluated_models:
        estimator.fit(X_train, y_train)
        predictions = estimator.predict(X_test)
        result_rows.append(
            {
                "Model": model_name,
                "Accuracy": accuracy_score(y_test, predictions),
                "Macro Precision": precision_score(
                    y_test, predictions, average="macro", zero_division=0
                ),
                "Macro Recall": recall_score(
                    y_test, predictions, average="macro", zero_division=0
                ),
                "Macro F1": f1_score(
                    y_test, predictions, average="macro", zero_division=0
                ),
            }
        )
    model_results = pd.DataFrame(result_rows)
    model_results.to_csv(output_path / "model_results.csv", index=False)

    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_validate(
        model,
        X,
        y,
        cv=outer_cv,
        scoring={
            "accuracy": "accuracy",
            "precision_macro": "precision_macro",
            "recall_macro": "recall_macro",
            "f1_macro": "f1_macro",
        },
        return_train_score=True,
        n_jobs=-1,
    )
    cv_table = pd.DataFrame(
        {
            "Fold": range(1, outer_cv.get_n_splits() + 1),
            "Test Accuracy": cv_scores["test_accuracy"],
            "Test Macro Precision": cv_scores["test_precision_macro"],
            "Test Macro Recall": cv_scores["test_recall_macro"],
            "Test Macro F1": cv_scores["test_f1_macro"],
            "Train Accuracy": cv_scores["train_accuracy"],
            "Train Macro F1": cv_scores["train_f1_macro"],
        }
    )
    cv_table.to_csv(output_path / "cross_validation_results.csv", index=False)

    report = classification_report(
        y_test,
        y_pred,
        labels=CATEGORY_ORDER,
        digits=4,
        zero_division=0,
    )
    report_text = (
        f"Best parameters: {search.best_params_}\n"
        f"Best training-set CV macro F1: {search.best_score_:.4f}\n"
        f"Held-out test accuracy: {accuracy_score(y_test, y_pred):.4f}\n"
        f"Held-out test macro F1: {f1_score(y_test, y_pred, average='macro'):.4f}\n"
        f"Five-fold CV accuracy: mean={cv_scores['test_accuracy'].mean():.4f}, "
        f"std={cv_scores['test_accuracy'].std():.4f}\n"
        f"Five-fold CV macro F1: mean={cv_scores['test_f1_macro'].mean():.4f}, "
        f"std={cv_scores['test_f1_macro'].std():.4f}\n\n"
        "Held-out classification report:\n"
        f"{report}"
    )
    (output_path / "classification_report.txt").write_text(report_text, encoding="utf-8")

    test_predictions = df.loc[X_test.index, ["Username", TARGET]].copy()
    test_predictions["Predicted Elo Category"] = y_pred
    test_predictions["Correct"] = (
        test_predictions[TARGET] == test_predictions["Predicted Elo Category"]
    )
    test_predictions.sort_index().to_csv(output_path / "test_predictions.csv", index=False)

    df[FEATURES].describe().T.to_csv(output_path / "descriptive_statistics.csv")
    category_summary = (
        df.groupby(TARGET)[FEATURES]
        .agg(["count", "mean", "median", "std", "min", "max"])
        .reindex(CATEGORY_ORDER)
    )
    category_summary.to_csv(output_path / "category_summary.csv")
    df[FEATURES].corr().to_csv(output_path / "correlation_matrix.csv")
    pd.DataFrame(search.cv_results_).sort_values("rank_test_score").to_csv(
        output_path / "grid_search_results.csv", index=False
    )

    permutation = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=50,
        random_state=RANDOM_STATE,
        scoring="accuracy",
    )
    importance = pd.DataFrame(
        {
            "Feature": FEATURES,
            "Mean Accuracy Decrease": permutation.importances_mean,
            "Standard Deviation": permutation.importances_std,
        }
    ).sort_values("Mean Accuracy Decrease", ascending=False)
    importance.to_csv(output_path / "permutation_importance.csv", index=False)

    metadata = {
        "random_state": RANDOM_STATE,
        "rows": int(len(df)),
        "training_rows": int(len(X_train)),
        "testing_rows": int(len(X_test)),
        "category_counts": df[TARGET].value_counts().sort_index().to_dict(),
        "best_parameters": search.best_params_,
        "best_training_cv_macro_f1": float(search.best_score_),
        "held_out_test_accuracy": float(accuracy_score(y_test, y_pred)),
        "held_out_test_macro_f1": float(f1_score(y_test, y_pred, average="macro")),
        "five_fold_cv_accuracy_mean": float(cv_scores["test_accuracy"].mean()),
        "five_fold_cv_accuracy_std": float(cv_scores["test_accuracy"].std()),
        "five_fold_cv_macro_f1_mean": float(cv_scores["test_f1_macro"].mean()),
        "five_fold_cv_macro_f1_std": float(cv_scores["test_f1_macro"].std()),
    }
    (output_path / "run_summary.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    create_visuals(df, y_test, pd.Series(y_pred, index=y_test.index), model_results, output_path)
    dump(model, output_path / "knn_model.joblib")



    print("Analysis complete.")
    print(f"Rows: {len(df)}")
    print(f"Category counts: {metadata['category_counts']}")
    print(f"Best parameters: {search.best_params_}")
    print(f"Held-out test accuracy: {metadata['held_out_test_accuracy']:.3f}")
    print(f"Held-out test macro F1: {metadata['held_out_test_macro_f1']:.3f}")
    print(f"Five-fold CV accuracy: {metadata['five_fold_cv_accuracy_mean']:.3f}")
    print(f"Five-fold CV macro F1: {metadata['five_fold_cv_macro_f1_mean']:.3f}")
    print(f"Outputs saved to: {output_path.resolve()}")




if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train and evaluate a KNN chess skill-category classifier."
    )
    parser.add_argument(
        "--input",
        default="chess_skill_final_dataset_125.csv",
        help="Path to the six-column chess player CSV file.",
    )
    parser.add_argument(
        "--output-dir",
        default="chess_knn_outputs_125",
        help="Directory where tables, figures, and the trained model will be saved.",
    )
    arguments = parser.parse_args()
    main(arguments.input, arguments.output_dir)
