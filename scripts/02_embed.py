# scripts/02_embed.py
# Запуск: python scripts/02_embed.py

import os
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import torch

# Шляхи до файлів
INPUT_FILE = "data/arxiv_subset.parquet"
OUTPUT_DIR = "embeddings"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "embeddings.npy")

def print_stats(embeddings):
    """Виведення статистики ембеддингів."""
    embedding_dim = embeddings.shape[1]
    first_norm = np.linalg.norm(embeddings[0])

    print("\n--- Статистика ---")
    print(f"Загальна кількість ембеддингів: {len(embeddings)}")
    print(f"Розмірність ембеддингів: {embedding_dim}")
    print(f"Норма першого ембеддингу: {first_norm:.4f} (очікується ~1.0)")
    print("------------------\n")

def main():
    # 1. Завантаження датасету
    if not os.path.exists(INPUT_FILE):
        print(f"Помилка: Файл {INPUT_FILE} не знайдено!")
        return

    print(f"Завантаження даних з {INPUT_FILE}...")
    df = pd.read_parquet(INPUT_FILE)
    num_records = len(df)

    # 1.1 Перевірка існуючих ембеддингів
    if os.path.exists(OUTPUT_FILE):
        print(f"Файл {OUTPUT_FILE} вже існує. Перевірка коректності...")
        try:
            embeddings = np.load(OUTPUT_FILE)
            if len(embeddings) == num_records:
                print(f"Знайдено {len(embeddings)} валідних ембеддингів. Пропускаємо генерацію.")
                print_stats(embeddings)
                return
            else:
                print(f"Попередження: Кількість ембеддингів ({len(embeddings)}) не збігається з кількістю записів ({num_records}).")
        except Exception as e:
            print(f"Помилка при читанні існуючого файлу: {e}")
        
        print("Буде запущено повторну генерацію.")

    # 2. Підготовка текстів: title + [SEP] + abstract
    # Модель specter2_base вимагає саме такий формат для коректної роботи
    print("Підготовка текстів для кодування...")
    texts = (df['title'] + " [SEP] " + df['abstract']).tolist()

    # 3. Ініціалізація моделі
    # Використовуємо GPU, якщо він доступний (cuda)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Завантаження моделі allenai/specter2_base на пристрій: {device}...")
    model = SentenceTransformer('allenai/specter2_base', device=device)

    # 4. Генерування ембеддингів
    print(f"Генерація ембеддингів для {len(texts)} записів (batch_size=64)...")
    embeddings = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True  # Ембеддинги матимуть одиничну норму
    )

    # 5. Виведення статистики
    print_stats(embeddings)

    # 6. Збереження результатів
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"Створено директорію: {OUTPUT_DIR}")

    np.save(OUTPUT_FILE, embeddings)
    print(f"Ембеддинги успішно збережені у {OUTPUT_FILE}")

if __name__ == "__main__":
    main()