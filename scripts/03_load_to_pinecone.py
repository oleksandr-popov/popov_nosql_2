# scripts/03_load_to_pinecone.py
# Запуск: python scripts/03_load_to_pinecone.py

import os
import time
import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

# Завантаження змінних середовища
load_dotenv()

INPUT_PARQUET = "data/arxiv_subset.parquet"
INPUT_EMBEDDINGS = "embeddings/embeddings.npy"
INDEX_NAME = "arxiv-papers"
VECTOR_DIM = 768
BATCH_SIZE = 200   # Оптимальний розмір батча для стабільного завантаження

# 1. Ініціалізація клієнта
api_key = os.environ.get("PINECONE_API_KEY")
if not api_key:
    raise ValueError("PINECONE_API_KEY не знайдено у файлі .env")

pc = Pinecone(api_key=api_key)

# 2. Створення індексу (якщо не існує)
if INDEX_NAME not in pc.list_indexes().names():
    print(f"Створюємо індекс '{INDEX_NAME}'...")
    pc.create_index(
        name=INDEX_NAME,
        dimension=VECTOR_DIM,
        metric="cosine", # Оскільки ми нормалізували вектори
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1" # Або інший регіон, доступний у безкоштовному тірі
        )
    )
    # Очікуємо ініціалізації індексу
    while not pc.describe_index(INDEX_NAME).status['ready']:
        time.sleep(1)
    print("Індекс створено та готовий до роботи.")
else:
    print(f"Індекс '{INDEX_NAME}' вже існує.")

# Підключення до індексу
index = pc.Index(INDEX_NAME)

# 3. Завантаження даних
print("Завантаження локальних даних...")
df = pd.read_parquet(INPUT_PARQUET)
embeddings = np.load(INPUT_EMBEDDINGS)

if len(df) != len(embeddings):
    raise ValueError("Невідповідність кількості записів у датасеті та ембеддингах!")

# 4. Підготовка та завантаження батчами
print(f"Починаємо завантаження {len(df)} векторів у Pinecone...")

for i in tqdm(range(0, len(df), BATCH_SIZE), desc="Upserting to Pinecone"):
    batch_end = min(i + BATCH_SIZE, len(df))
    
    # Формуємо список об'єктів для завантаження
    upsert_data = []
    for idx in range(i, batch_end):
        row = df.iloc[idx]
        
        # Обрізаємо текст метаданих згідно з вимогами
        metadata = {
            "arxiv_id": str(row["id"]),
            "title": str(row["title"]),
            "abstract": str(row["abstract"])[:500], # до 500 символів
            "authors": str(row["authors"])[:200],   # до 200 символів
            "year": int(row["year"]),
            "category": str(row["category"])
        }
        
        upsert_data.append({
            "id": str(row["id"]),
            "values": embeddings[idx].tolist(), # Pinecone очікує список (list), а не numpy array
            "metadata": metadata
        })
    
    # Відправляємо батч
    index.upsert(vectors=upsert_data)

# 5. Перевірка статусу
print("\nЗавантаження завершено!")
time.sleep(2) # Коротка пауза для оновлення статистики на стороні Pinecone
stats = index.describe_index_stats()
print(f"Загальна кількість векторів в індексі: {stats['total_vector_count']}")