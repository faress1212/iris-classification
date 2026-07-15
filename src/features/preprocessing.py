"""
تجهيز بيانات Iris قبل التدريب: تقسيمها إلى Train/Test، وتوحيد المقياس.

ملحوظة: في بعض المشاريع (زي بيانات مرضى السكري) بيتم استبدال القيم
اللي = 0 بالمتوسط، لأن صفر في عمود زي "ضغط الدم" يبقى غلط طبيًا وده
معناه قيمة مفقودة. في داتاسيت Iris الأمر مختلف: القياسات (طول/عرض
البتلة والكأس) قيمها الطبيعية دايمًا أكبر من صفر، فمفيش داعي لخطوة
استبدال الأصفار هنا.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from src.utils.config import RANDOM_STATE, TARGET_COLUMN, TEST_SIZE


def split_data(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
):
    """
    تقسيم البيانات إلى Train / Test.

    Args:
        df (pd.DataFrame): البيانات كاملة.
        target_col (str): اسم عمود الهدف (species).
        test_size (float): نسبة بيانات الاختبار.
        random_state (int): رقم ثابت عشان النتيجة تكون قابلة للتكرار.

    Returns:
        tuple: X_train, X_test, y_train, y_test
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]

    return train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
    )


def scale_features(X_train, X_test):
    """
    توحيد مقياس الخصائص (Min-Max Scaling) بين 0 و 1.

    مهم لخوارزميات زي KNN اللي بتعتمد على المسافة بين النقط: لازم
    كل الخصائص تكون بنفس المقياس عشان محدش يغلب على التاني.

    الـ scaler بيتدرب على X_train بس (fit_transform)، وبعدين بيتطبق
    على X_test بنفس القيم اللي اتعلمها (transform فقط) — عشان نمنع
    "تسريب" معلومات من بيانات الاختبار لعملية التدريب.

    Args:
        X_train: خصائص التدريب.
        X_test: خصائص الاختبار.

    Returns:
        tuple: (X_train_scaled, X_test_scaled, scaler المدرب)
    """
    scaler = MinMaxScaler(feature_range=(0, 1))
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler
