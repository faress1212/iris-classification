"""
تحميل بيانات زهور Iris.

الداتاسيت الشهيرة من UCI Machine Learning Repository:
https://archive.ics.uci.edu/dataset/53/iris

فيها 150 عينة، 3 أنواع من الزهور (50 عينة لكل نوع):
Iris-setosa, Iris-versicolor, Iris-virginica
"""

import os

import pandas as pd

from src.utils.config import COLUMN_NAMES, RAW_DATA_PATH


def load_data(path: str = RAW_DATA_PATH) -> pd.DataFrame:
    """
    تحميل ملف iris.data وتحويله لـ DataFrame بأسماء أعمدة واضحة.

    ملف iris.data الأصلي مفيهوش صف عناوين (header)، فبنضيف أسماء
    الأعمدة يدويًا.

    Args:
        path (str): مسار الملف (افتراضيًا data/raw/iris.data)

    Returns:
        pd.DataFrame: البيانات بأسماء أعمدة واضحة.

    Raises:
        FileNotFoundError: لو الملف مش موجود.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"الملف مش موجود في '{path}'.\n"
            "حمّل الداتاسيت من UCI Machine Learning Repository:\n"
            "https://archive.ics.uci.edu/dataset/53/iris\n"
            "وحط ملف 'iris.data' جوه فولدر data/raw/"
        )
    return pd.read_csv(path, header=None, names=COLUMN_NAMES)
