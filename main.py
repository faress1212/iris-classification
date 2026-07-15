"""
نقطة تشغيل مشروع تصنيف زهور Iris، خطوة بخطوة.

يتطلب وجود data/raw/iris.data (شوف data/README.md لطريقة التحميل).

تشغيل:
    python main.py
"""

from src.data.load_data import load_data
from src.features.preprocessing import scale_features, split_data
from src.models.train_model import evaluate_model, get_model, save_model, train_model
from src.visualization.eda_plots import plot_pairplot, plot_species_distribution


def main():
    # 1. تحميل البيانات
    df = load_data()
    print("شكل البيانات:", df.shape)
    print(df.head())

    # 2. رسومات استكشافية (EDA)
    plot_species_distribution(df)
    plot_pairplot(df)

    # 3. تقسيم البيانات لتدريب واختبار
    X_train, X_test, y_train, y_test = split_data(df)
    print(f"\nحجم بيانات التدريب: {len(X_train)}")
    print(f"حجم بيانات الاختبار: {len(X_test)}")

    # 4. توحيد مقياس الخصائص
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)

    # 5. تدريب موديل KNN
    model = get_model()
    model = train_model(model, X_train_scaled, y_train)

    # 6. تقييم الموديل
    results = evaluate_model(model, X_test_scaled, y_test)
    print("\nConfusion Matrix:")
    print(results["confusion_matrix"])
    print(f"\nF1-score: {results['f1_score']:.4f}")
    print(f"Accuracy: {results['accuracy']:.4f}")

    # 7. حفظ الموديل
    save_model(model, "knn_model.pkl")


if __name__ == "__main__":
    main()
