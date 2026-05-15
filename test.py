import joblib

# Загружаем модель
model = joblib.load('language_detector.pkl')

text = "Sie erholten sich nach der langen Reise."
pred = model.predict([text])      
prob = model.predict_proba([text])

print(f"Язык: {pred[0]}")
print(f"Уверенность: {prob[0].max():.4f}")

texts = [
    "Sie erholten sich.",
    "Hello, how are you?",
    "Bonjour tout le monde",
    "Всем приет ало ку?"
]

predictions = model.predict(texts)
probabilities = model.predict_proba(texts)

for t, p, proba in zip(texts, predictions, probabilities):
    confidence = proba.max()
    print(f"Текст: {t[:50]:<50} → {p} (уверенность: {confidence:.3f})")