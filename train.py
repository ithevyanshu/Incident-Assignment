"""Train the incident assignment model."""
# Steps: 1 load and split, 2 model, 3 validation and metrics,
#        4 MLflow tracking, 5 confidence threshold
from pathlib import Path

import mlflow
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, top_k_accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# Settings. Step 1: files and columns
DATA = Path(__file__).parent / "data" / "incidents.csv"
TARGET = "assignment_group"
TEXT_COLUMNS = ["short_description", "description"]
CATEGORY_COLUMNS = ["category", "subcategory", "configuration_item", "priority", "location", "caller_department"]
# Step 3: October is used for validation
VALID_FROM = "2026-10-01"
# Step 1: November is kept for the final test
TEST_FROM = "2026-11-01"
# Step 5: business targets for auto-assignment
MIN_PRECISION = 0.95
MIN_COVERAGE = 0.60


# Step 1: read the CSV and join the two description fields into one text column
def load_data():
    # keep_default_na=False reads blank fields as empty text instead of NaN
    df = pd.read_csv(DATA, parse_dates=["created_at"], keep_default_na=False)
    df["text"] = df[TEXT_COLUMNS].agg(" ".join, axis=1)
    return df


# Step 1 (changed in Step 3): split by date into train, validation and test
def split_by_time(df):
    """Train on the oldest incidents, tune on October, keep November for the end."""
    # Only these columns reach the model, so later information cannot leak in
    features = ["text", *CATEGORY_COLUMNS]
    train = df[df["created_at"] < VALID_FROM]
    valid = df[(df["created_at"] >= VALID_FROM) & (df["created_at"] < TEST_FROM)]
    test = df[df["created_at"] >= TEST_FROM]
    return [(part[features], part[TARGET]) for part in (train, valid, test)]


# Step 2: convert text and categories to numbers, then apply Logistic Regression
def build_model():
    """Turn text and categories into numbers, then classify."""
    prepare = ColumnTransformer([
        ("text", TfidfVectorizer(ngram_range=(1, 2), min_df=5), "text"),
        ("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORY_COLUMNS),
    ])
    return Pipeline([
        ("prepare", prepare),
        ("classify", LogisticRegression(max_iter=300)),
    ])


# Step 3: print the scores. Step 4: also return them so MLflow can save them
def evaluate(model, X, y):
    predicted = model.predict(X)
    probabilities = model.predict_proba(X)
    metrics = {
        "accuracy": accuracy_score(y, predicted),
        "macro_f1": f1_score(y, predicted, average="macro"),
        "top3_accuracy": top_k_accuracy_score(y, probabilities, k=3, labels=model.classes_),
    }
    for name, value in metrics.items():
        print(f"{name}: {value:.3f}")
    report = classification_report(y, predicted, digits=2)
    print(report)
    return metrics, report


# Step 5: how many incidents are auto-assigned at a threshold, and how many correctly
def coverage_and_precision(model, X, y, threshold):
    """Share of incidents auto-assigned at this confidence, and how often that is right."""
    probabilities = model.predict_proba(X)
    confident = probabilities.max(axis=1) >= threshold
    if not confident.any():
        return 0.0, 0.0
    predicted = model.classes_[probabilities.argmax(axis=1)]
    correct = predicted[confident] == y.to_numpy()[confident]
    return float(confident.mean()), float(correct.mean())


# Step 5: find the lowest tested threshold that meets the precision target
def choose_threshold(model, X, y):
    """The lowest threshold that is precise enough, so that coverage is highest."""
    print("threshold  coverage  precision")
    chosen = None
    for threshold in [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]:
        coverage, precision = coverage_and_precision(model, X, y, threshold)
        print(f"{threshold:9.2f}  {coverage:8.1%}  {precision:9.1%}")
        if chosen is None and precision >= MIN_PRECISION:
            chosen = threshold
    if chosen is None:
        raise SystemExit("No threshold reaches the precision target.")
    return chosen


# Runs everything in order when you execute: python train.py
if __name__ == "__main__":
    # Steps 1 and 3: load the data and split it
    train, valid, test = split_by_time(load_data())
    print(f"Train: {len(train[0]):,}  Validation: {len(valid[0]):,}  Test: {len(test[0]):,}")

    # Step 4: choose where runs are recorded
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("incident-assignment")
    with mlflow.start_run(run_name="tfidf-logistic-regression"):
        # Step 2: build and train the model
        model = build_model()
        model.fit(*train)
        # Step 3: score the model on October
        print("\nValidation results (October)")
        metrics, report = evaluate(model, *valid)

        # Step 4: save settings, scores, report and model
        mlflow.log_params({"algorithm": "logistic_regression", "ngram_range": "1-2", "min_df": 5, "max_iter": 300})
        mlflow.log_metrics(metrics)
        mlflow.log_text(report, "classification_report.txt")
        mlflow.sklearn.log_model(model, name="model", registered_model_name="incident-assignment")

        # Step 5: pick the threshold on October
        print("Choosing the threshold on October")
        threshold = choose_threshold(model, *valid)

        # Final check: November is used only after every choice has been made
        coverage, precision = coverage_and_precision(model, *test, threshold)
        passed = coverage >= MIN_COVERAGE and precision >= MIN_PRECISION
        print(f"\nNovember at threshold {threshold:.2f}: coverage {coverage:.1%}, precision {precision:.1%}")
        print("Target met" if passed else "Target NOT met")
        mlflow.log_params({"threshold": threshold})
        mlflow.log_metrics({"test_coverage": coverage, "test_precision": precision})
