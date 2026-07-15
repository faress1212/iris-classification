# Iris Classification

A simple Data Science project that classifies Iris flowers into one of three species using the **K-Nearest Neighbors (KNN)** algorithm.

## Project Overview

The dataset contains **150 Iris flower samples**, each with four features:

- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

The goal is to classify each flower into one of the following species:

- `Iris-setosa`
- `Iris-versicolor`
- `Iris-virginica`

This is a classic **Multi-class Classification** problem and is commonly used to introduce the fundamentals of Machine Learning.

## Project Structure

```
iris-classification/
├── data/
│   ├── raw/                     # Place iris.data here
│   └── README.md
├── src/
│   ├── data/
│   │   └── load_data.py         # Load the dataset
│   ├── features/
│   │   └── preprocessing.py     # Train/test split & feature scaling
│   ├── models/
│   │   └── train_model.py       # Train, evaluate, and save the KNN model
│   ├── visualization/
│   │   └── eda_plots.py         # Exploratory Data Analysis (EDA)
│   └── utils/
│       └── config.py            # Project paths and constants
├── models/                      # Saved model (.pkl)
├── reports/figures/             # Saved visualizations
├── main.py                      # Runs the complete pipeline
└── requirements.txt
```

## How to Run

1. Download the dataset from **UCI** (see `data/README.md`) and place it in:

   ```
   data/raw/iris.data
   ```

2. Install the required dependencies:

   ```
   pip install -r requirements.txt
   ```

3. Run the project:

   ```
   python main.py
   ```

## Model Used

The project uses the **K-Nearest Neighbors (KNN)** algorithm from the **scikit-learn** library (not implemented from scratch).

To classify a new sample, the model finds its **11 nearest neighbors (K = 11)** in the training dataset using **Euclidean distance**, then predicts the class based on the majority vote of those neighbors.

## Important Note

The original implementation included a preprocessing step that replaced values equal to **0** with the column mean. This approach is useful for datasets such as the **Pima Indians Diabetes Dataset**, where zeros may represent missing values.

This step was removed in this project because the Iris dataset contains valid flower measurements, which are naturally greater than zero.

## Evaluation

The model is evaluated using the following metrics:

- **Accuracy** – The percentage of correctly classified samples.
- **Weighted F1-Score** – A weighted average of Precision and Recall across all classes.
- **Confusion Matrix** – Provides a detailed view of the model's predictions by comparing the predicted and actual classes.