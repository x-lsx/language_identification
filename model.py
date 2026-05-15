import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Загрузка данных
df = pd.read_csv('sampled_sentences.csv', sep='\t', header=None, names=["text", "lang"])

print(df['lang'].value_counts())  # смотрим баланс классов

# 2. Разделение на train/test
X = df['text']
y = df['lang']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Создаём пайплайн
pipe = Pipeline([
    ('tfidf', TfidfVectorizer(
        analyzer='char_wb',
        ngram_range=(2, 6),
        max_features=120000,
        lowercase=True,
        strip_accents='unicode',
        min_df=2,           # игнорировать очень редкие n-граммы
    )),
    ('clf', LogisticRegression(
        max_iter=1000,
        C=12,               # сила регуляризации (чем выше — тем сильнее)
        solver='lbfgs',  # важно для >2 классов
        n_jobs=-1
    ))
])

# 4. Обучение
print("Обучаем модель...")
pipe.fit(X_train, y_train)

# 5. Оценка
score = pipe.score(X_test, y_test)
print(f"Accuracy: {score:.5f}")

# Подробный отчёт
y_pred = pipe.predict(X_test)
print(classification_report(y_test, y_pred))

joblib.dump(pipe, 'language_detector.pkl', compress=3)

print("Модель успешно сохранена как 'language_detector.pkl'")
# Confusion Matrix (чтобы видеть, какие языки путаются)


cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(10,8))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=pipe.classes_, yticklabels=pipe.classes_)
plt.show()

