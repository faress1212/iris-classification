"""
تدريب وتقييم موديل KNN (K-Nearest Neighbors) لتصنيف نوع زهرة Iris.

بنستخدم موديل جاهز من scikit-learn (مش مبني من الصفر).
فكرة KNN ببساطة: عشان نصنف عينة جديدة، الموديل بيشوف أقرب K عينات
ليها في بيانات التدريب، وياخد "رأي الأغلبية" بينهم كتصنيف للعينة الجديدة.
"""

import os

import joblib
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.neighbors import KNeighborsClassifier

from src.utils.config import MODELS_DIR, N_NEIGHBORS


def get_model(n_neighbors: int = N_NEIGHBORS) -> KNeighborsClassifier:
    """
    تجهيز موديل KNN (لسه مش متدرب).

    Args:
        n_neighbors (int): عدد أقرب الجيران (K) اللي الموديل هيقارن بيهم.

    Returns:
        KNeighborsClassifier: الموديل جاهز للتدريب.
    """
    return KNeighborsClassifier(n_neighbors=n_neighbors, p=2, metric="euclidean")


def train_model(model, X_train, y_train):
    """
    تدريب الموديل على بيانات التدريب.

    Args:
        model: موديل KNN غير مدرب.
        X_train: خصائص التدريب (بعد الـ scaling).
        y_train: القيم الحقيقية للتدريب.

    Returns:
        الموديل بعد التدريب.
    """
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test) -> dict:
    """
    تقييم الموديل: Confusion Matrix, F1-score, Accuracy.

    Args:
        model: موديل مدرب.
        X_test: خصائص الاختبار (بعد الـ scaling).
        y_test: القيم الحقيقية للاختبار.

    Returns:
        dict: نتائج التقييم.
    """
    y_pred = model.predict(X_test)

    return {
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred, average="weighted"),
        "accuracy": accuracy_score(y_test, y_pred),
    }


def save_model(model, filename: str) -> None:
    """
    حفظ موديل مدرب كملف .pkl في فولدر models/

    Args:
        model: الموديل المدرب.
        filename (str): اسم الملف، مثلاً "knn_model.pkl"
    """
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = os.path.join(MODELS_DIR, filename)
    joblib.dump(model, path)
    print(f"Model Saved At : {path}")
