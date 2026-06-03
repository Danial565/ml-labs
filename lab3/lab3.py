
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# 1. Загрузка и предобработка текста
with open('text.txt', 'r', encoding='utf-8') as f:
    text = f.read().lower()

chars = sorted(list(set(text)))
char_to_idx = {c: i for i, c in enumerate(chars)}
idx_to_char = {i: c for i, c in enumerate(chars)}

# Нарезка текста на последовательности
seq_length = 40
step = 3
sentences = []
next_chars = []

for i in range(0, len(text) - seq_length, step):
    sentences.append(text[i: i + seq_length])
    next_chars.append(text[i + seq_length])

# Векторизация (One-Hot Encoding)
X = np.zeros((len(sentences), seq_length, len(chars)), dtype=np.bool_)
y = np.zeros((len(sentences), len(chars)), dtype=np.bool_)

for i, sentence in enumerate(sentences):
    for t, char in enumerate(sentence):
        X[i, t, char_to_idx[char]] = 1
    y[i, char_to_idx[next_chars[i]]] = 1

# 2. Создание и компиляция модели LSTM
model = Sequential([
    LSTM(128, input_shape=(seq_length, len(chars))),
    Dense(len(chars), activation='softmax')
])
model.compile(loss='categorical_crossentropy', optimizer='adam')

# 3. Обучение
model.fit(X, y, batch_size=64, epochs=50, verbose=1)


# 4. Функция сэмплирования с температурой
def sample(preds, temperature=0.6):
    preds = np.asarray(preds).astype('float64')
    preds = np.log(preds + 1e-7) / temperature
    exp_preds = np.exp(preds)
    preds = exp_preds / np.sum(exp_preds)
    probas = np.random.multinomial(1, preds, 1)
    return np.argmax(probas)


# 5. Генерация текста
start_idx = 0
seed_text = text[start_idx: start_idx + seq_length]
generated = seed_text
print(f"Сид (начало): '{seed_text}'\nРезультат генерации:")

for _ in range(150):
    x_pred = np.zeros((1, seq_length, len(chars)))
    for t, char in enumerate(seed_text):
        x_pred[0, t, char_to_idx[char]] = 1

    preds = model.predict(x_pred, verbose=0)[0]
    next_idx = sample(preds, temperature=0.6)
    next_char = idx_to_char[next_idx]

    generated += next_char
    seed_text = seed_text[1:] + next_char

print(generated)