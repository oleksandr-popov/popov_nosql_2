# scripts/04_search.py
# Запуск: python scripts/04_search.py

import os
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.spatial.distance import cdist

load_dotenv()

# Налаштування
INDEX_NAME = "arxiv-papers"
MODEL_NAME = 'allenai/specter2_base'
DATA_PATH = "data/arxiv_subset.parquet"
EMBEDDINGS_PATH = "embeddings/embeddings.npy"

# 1. Підключення до Pinecone та завантаження моделі
print("Ініціалізація...")
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet(DATA_PATH)

# 2. Функція кодування запиту
def encode_query(query):
    # Модель очікує нормалізовані вектори для коректного порівняння
    return model.encode(query, normalize_embeddings=True).tolist()

def display_results(matches, search_type=""):
    print(f"\n--- Результати: {search_type} ---")
    for i, res in enumerate(matches):
        metadata = res.get('metadata', {})
        score = res.get('score', 'N/A')
        print(f"{i+1}. [{metadata.get('category')}] {metadata.get('title')} ({metadata.get('year')})")
        print(f"   Score: {score:.4f}")
        print(f"   Abstract: {metadata.get('abstract')[:150]}...\n")

# 3. Чистий семантичний пошук
query_text = "teaching machines to recognize objects in pictures"
print(f"Виконуємо пошук за запитом: '{query_text}'")
query_vector = encode_query(query_text)

results = index.query(
    vector=query_vector,
    top_k=5,
    include_metadata=True
)
display_results(results['matches'], "Семантичний пошук")

# 4. Пошук з фільтрацією
print("Виконуємо пошук з фільтрацією...")

# Приклад A: Reinforcement learning, >= 2021, cs.LG
results_filtered_a = index.query(
    vector=encode_query("reinforcement learning"),
    filter={
        "year": {"$gte": 2021},
        "category": {"$eq": "cs.LG"}
    },
    top_k=5,
    include_metadata=True
)
display_results(results_filtered_a['matches'], "RL | >= 2021 | cs.LG")

# Приклад B: Старі статті (до 2015 року)
results_filtered_b = index.query(
    vector=encode_query("neural networks"),
    filter={
        "year": {"$lt": 2015}
    },
    top_k=5,
    include_metadata=True
)
display_results(results_filtered_b['matches'], "Neural Networks | < 2015")

# 5. Локальне порівняння метрик схожості
print("Порівняння метрик схожості на локальних даних...")
local_embeddings = np.load(EMBEDDINGS_PATH)
q_vec = np.array(query_vector).reshape(1, -1)

# Обчислення метрик
# Cosine Similarity
cos_sim = cosine_similarity(q_vec, local_embeddings)[0]

# Dot Product (для нормалізованих векторів має бути ідентичним Cosine)
dot_prod = np.dot(local_embeddings, q_vec.T).flatten()

# L2-distance (Euclidean) - тут чим МЕНШЕ значення, тим краще
l2_dist = cdist(q_vec, local_embeddings, metric='euclidean')[0]

def get_top_k_indices(scores, k=5, reverse=True):
    if reverse: # Для подібності (більше = краще)
        return np.argsort(scores)[::-1][:k]
    else: # Для відстані (менше = краще)
        return np.argsort(scores)[:k]

top_cos = get_top_k_indices(cos_sim)
top_dot = get_top_k_indices(dot_prod)
top_l2 = get_top_k_indices(l2_dist, reverse=False)

print("\nТОП-5 за метриками (індекси статей):")
print(f"Cosine Similarity: {top_cos.tolist()}")
print(f"Dot Product:       {top_dot.tolist()}")
print(f"L2 Distance:       {top_l2.tolist()}")

if np.array_equal(top_cos, top_dot):
    print("\nРезультат: Cosine та Dot Product ідентичні (завдяки нормалізації).")
if np.array_equal(top_cos, top_l2):
    print("Результат: L2 дає той самий порядок релевантності, що й Cosine.")