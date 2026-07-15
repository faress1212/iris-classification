"""
Model training and evaluation utilities for the Iris Classification project.

Compares multiple classifiers so we can see which performs best on this
dataset, rather than committing to a single model upfront.
"""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


def get_models(random_state: int = 42) -> dict:
    """
    Build the dictionary of candidate classification models.

    Includes the original KNN configuration (n_neighbors=11, euclidean
    distance) alongside several other common classifiers for comparison.

    Args:
        random_state (int): Random seed for reproducibility.

    Returns:
        dict: Mapping of model name -> unfitted scikit-learn estimator.
    """
    return {
        "KNN": KNeighborsClassifier(n_neighbors=11, p=2, metric="euclidean"),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(random_state=random_state),
        "Random Forest": RandomForestClassifier(random_state=random_state),
        "SVM": SVC(),
    }


def split_and_scale(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, random_state: int = 0):
    """
    Split features/target into train/test sets, then scale features to
    [0, 1] using MinMaxScaler.

    The scaler is fit only on the training data and applied to both train
    and test sets, to avoid leaking test-set statistics into training.

    Args:
        X (pd.DataFrame): Feature matrix.
        y (pd.Series): Target vector.
        test_size (float): Proportion of the dataset to include in the test split.
        random_state (int): Random seed for reproducibility.

    Returns:
        tuple: X_train_scaled, X_test_scaled, y_train, y_test, fitted_scaler
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, random_state=random_state, test_size=test_size
    )

    scaler = MinMaxScaler(feature_range=(0, 1))
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


def train_and_evaluate(models: dict, X_train, X_test, y_train, y_test) -> pd.DataFrame:
    """
    Fit each model and compute accuracy + weighted F1 score on the test set.

    Args:
        models (dict): Mapping of model name -> unfitted estimator.
        X_train, X_test, y_train, y_test: Train/test split data.

    Returns:
        pd.DataFrame: Rows = models, columns = [accuracy, f1_weighted],
                      sorted by accuracy descending.
    """
    results = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        results[name] = {
            "accuracy": accuracy_score(y_test, y_pred),
            "f1_weighted": f1_score(y_test, y_pred, average="weighted"),
        }

    return pd.DataFrame(results).T.sort_values("accuracy", ascending=False)


def print_confusion_matrix(model, X_test, y_test) -> None:
    """
    Print the confusion matrix for a fitted model.

    Args:
        model: A fitted scikit-learn classifier.
        X_test: Test feature matrix.
        y_test: True test labels.
    """
    y_pred = model.predict(X_test)
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
