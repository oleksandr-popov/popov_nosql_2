# scripts/05_chunking.py
# Запуск: python scripts/05_chunking.py

import os
import re
import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer

load_dotenv()

# Налаштування
MODEL_NAME = "allenai/specter2_base"
VECTOR_DIM = 768
FIXED_INDEX = "arxiv-chunks-fixed"
SEMANTIC_INDEX = "arxiv-chunks-semantic"
BATCH_SIZE = 100

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
model = SentenceTransformer(MODEL_NAME)

# 1. Підготовка даних (ТОП-30 довгих анотацій)
df = pd.read_parquet("data/arxiv_subset.parquet")
df['abstract_len'] = df['abstract'].str.len()
top_30_papers = df.nlargest(30, 'abstract_len').copy()

# 2. Стратегії чанкінгу
def get_fixed_chunks(text, size=100, overlap=20):
    words = text.split()
    chunks = []
    for i in range(0, len(words), size - overlap):
        chunk = " ".join(words[i:i + size])
        chunks.append(chunk)
        if i + size >= len(words): break
    return chunks

def get_semantic_chunks(text, max_words=100):
    # Грубий спліт по реченнях
    sentences = re.split(r'(?<=[.!?]) +', text)
    chunks = []
    current_chunk = []
    current_count = 0
    
    for sent in sentences:
        sent_len = len(sent.split())
        if current_count + sent_len > max_words and current_chunk:
            chunks.append(" ".join(current_chunk))
            current_chunk = []
            current_count = 0
        current_chunk.append(sent)
        current_count += sent_len
    
    if current_chunk:
        chunks.append(" ".join(current_chunk))
    return chunks

# 3. Створення індексів
for name in [FIXED_INDEX, SEMANTIC_INDEX]:
    if name not in pc.list_indexes().names():
        print(f"Створення індексу {name}...")
        pc.create_index(
            name=name, dimension=VECTOR_DIM, metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1")
        )

def process_and_upload(index_name, strategy_func):
    index = pc.Index(index_name)
    all_vectors = []
    
    print(f"\nОбробка для {index_name}...")
    for _, row in tqdm(top_30_papers.iterrows(), total=30):
        chunks = strategy_func(row['abstract'])
        
        # Модель specter2 очікує формат: Title + [SEP] + Content
        texts_to_embed = [f"{row['title']} [SEP] {c}" for c in chunks]
        embeddings = model.encode(texts_to_embed, normalize_embeddings=True)
        
        for i, (chunk_text, emb) in enumerate(zip(chunks, embeddings)):
            all_vectors.append({
                "id": f"{row['id']}_ch{i}_{index_name}",
                "values": emb.tolist(),
                "metadata": {
                    "arxiv_id": row['id'],
                    "title": row['title'],
                    "text": chunk_text[:1000], # Обмеження метаданих
                    "chunk_num": i,
                    "year": row['year'],
                    "category": row['category']
                }
            })
            
            if len(all_vectors) >= BATCH_SIZE:
                index.upsert(vectors=all_vectors)
                all_vectors = []
                
    if all_vectors:
        index.upsert(vectors=all_vectors)

# Завантаження
process_and_upload(FIXED_INDEX, get_fixed_chunks)
process_and_upload(SEMANTIC_INDEX, get_semantic_chunks)

# 4. Функція пошуку
def search_demo(query):
    print(f"\n{'='*20}\nПОШУК: '{query}'")
    v = model.encode(query, normalize_embeddings=True).tolist()
    
    for name in [FIXED_INDEX, SEMANTIC_INDEX]:
        print(f"\n--- Результати з {name} ---")
        res = pc.Index(name).query(vector=v, top_k=3, include_metadata=True)
        for m in res['matches']:
            print(f"Score: {m['score']:.4f} | {m['metadata']['title'][:50]}...")
            print(f"Chunk: {m['metadata']['text'][:120]}...\n")

# Тестування
search_demo("experimental verification of neural network stability")