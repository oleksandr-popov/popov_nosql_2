# scripts/06_hybrid_search.py
# Запуск: python scripts/06_hybrid_search.py

import os
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 10  # Беремо більше для RRF
RRF_K = 60  # Константа згладжування для RRF

# 1. Ініціалізація
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet").reset_index(drop=True)

# Підготовка BM25
print("Будуємо BM25 індекс...")
# Токенізація: заголовок + абстракт
tokenized_corpus = [
    (str(row['title']) + " " + str(row['abstract'])).lower().split() 
    for _, row in df.iterrows()
]
bm25 = BM25Okapi(tokenized_corpus)

# 2. Функції пошуку
def search_bm25(query, k=TOP_K):
    tokenized_query = query.lower().split()
    scores = bm25.get_scores(tokenized_query)
    top_indices = np.argsort(scores)[::-1][:k]
    return [{"id": f"paper_{i}", "score": scores[i], "rank": r+1} for r, i in enumerate(top_indices)]

def search_vector(query, k=TOP_K):
    v = model.encode(query, normalize_embeddings=True).tolist()
    res = index.query(vector=v, top_k=k, include_metadata=False)
    return [{"id": m['id'], "score": m['score'], "rank": r+1} for r, m in enumerate(res['matches'])]

def hybrid_rrf(bm25_results, vector_results, k=RRF_K, top_n=5):
    rrf_scores = {}
    
    # Обробка обох списків
    for rank_list in [bm25_results, vector_results]:
        for item in rank_list:
            doc_id = item['id']
            rank = item['rank']
            # Формула RRF: 1 / (k + rank)
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1.0 / (k + rank)
    
    # Сортування за RRF скором
    sorted_rrf = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return [{"id": doc_id, "rrf_score": score} for doc_id, score in sorted_rrf[:top_n]]

def display_hybrid_results(query, bm25_res, vec_res, hybrid_res):
    print(f"\n{'='*80}\nЗАПИТ: {query}\n{'='*80}")
    
    # Створюємо мапу для швидкого доступу до даних за ID
    id_to_idx = {f"paper_{i}": i for i in range(len(df))}
    
    print("\n[ТОП-3 BM25]")
    for i in range(3):
        idx = id_to_idx[bm25_res[i]['id']]
        print(f"  {i+1}. {df.iloc[idx]['title'][:60]}...")

    print("\n[ТОП-3 VECTOR]")
    for i in range(3):
        idx = id_to_idx[vec_res[i]['id']]
        print(f"  {i+1}. {df.iloc[idx]['title'][:60]}...")

    print("\n[ГІБРИДНИЙ ТОП-5 (RRF)]")
    for i, res in enumerate(hybrid_res):
        idx = id_to_idx[res['id']]
        row = df.iloc[idx]
        print(f"  {i+1}. Score: {res['rrf_score']:.4f} | {row['title']} ({row['year']})")

# 3. Демонстрація
queries = [
    "BERT fine-tuning",                                     # Точний термін
    "Yann LeCun convolutional networks",                   # Ім'я автора
    "making computers understand human emotions from text" # Перефразування
]

for q in queries:
    b_res = search_bm25(q)
    v_res = search_vector(q)
    h_res = hybrid_rrf(b_res, v_res)
    display_hybrid_results(q, b_res, v_res, h_res)