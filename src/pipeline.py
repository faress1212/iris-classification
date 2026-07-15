"""
End-to-end pipeline function for the Iris Classification project.
Chains data loading, preprocessing, splitting/scaling, and multi-model
training/evaluation, driven by config.yaml.
"""

import os

import joblib

from src.data.load_data import load_data, replace_zero_placeholders
from src.models.train_models import get_models, split_and_scale, train_and_evaluate
from src.utils.config import load_config


def run_pipeline(config: dict = None) -> dict:
    """
    Run the full Iris classification pipeline: load data, handle zero
    placeholders, split/scale, train, and compare all candidate models.

    Args:
        config (dict, optional): Parsed config. Loads config/config.yaml
                                  if not provided.

    Returns:
        dict: {
            "results": DataFrame of model_name -> [accuracy, f1_weighted],
            "best_model_name": str,
            "best_model": fitted estimator,
        }
    """
    config = config or load_config()

    # 1. Load & preprocess
    df = load_data()
    feature_cols = config["features"]["columns"]
    df = replace_zero_placeholders(df, feature_cols)

    # 2. Split features/target
    target_col = config["features"]["target_col"]
    X = df[feature_cols]
    y = df[target_col]

    X_train, X_test, y_train, y_test, scaler = split_and_scale(
        X, y,
        test_size=config["split"]["test_size"],
        random_state=config["split"]["random_state"],
    )

    # 3. Train & compare models
    models = get_models()
    results = train_and_evaluate(models, X_train, X_test, y_train, y_test)
    best_model_name = results.index[0]
    best_model = models[best_model_name]

    # 4. Save the best model
    model_path = config["output"]["model_path"]
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(best_model, model_path)

    return {
        "results": results,
        "best_model_name": best_model_name,
        "best_model": best_model,
    }
