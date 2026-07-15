# Data

المشروع بيستخدم داتاسيت **Iris** الشهيرة من UCI Machine Learning Repository.

حمّلها من هنا:
https://archive.ics.uci.edu/dataset/53/iris

بعد التحميل، حط ملف `iris.data` هنا بالظبط:
```
data/raw/iris.data
```

**نبذة عن الداتاسيت:**
- 150 عينة (50 لكل نوع من 3 أنواع)
- 4 خصائص رقمية: sepal_length, sepal_width, petal_length, petal_width
- عمود الهدف: species (Iris-setosa / Iris-versicolor / Iris-virginica)
- الملف الأصلي من UCI مفيهوش صف عناوين (header) — الكود بيضيف الأسماء تلقائيًا
