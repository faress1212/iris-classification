"""
إعدادات ومسارات المشروع، كلها في مكان واحد عشان سهل نغيرها.
"""

import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

RAW_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "raw", "iris.data")

MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
FIGURES_DIR = os.path.join(PROJECT_ROOT, "reports", "figures")

# أسماء الأعمدة (ملف iris.data الأصلي من UCI مفيهوش أسماء أعمدة)
COLUMN_NAMES = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
    "species",
]

TARGET_COLUMN = "species"
TEST_SIZE = 0.2
RANDOM_STATE = 0
N_NEIGHBORS = 11
