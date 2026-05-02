# Інструкція з відтворення проекту (Pinecone Vector Search & RAG)

Цей проект демонструє роботу з векторною базою даних Pinecone для наукових статей ArXiv.

> [!IMPORTANT]
> Усі етапи проекту (від налаштування середовища до фінального пошуку) можна виконати автоматично за допомогою одного скрипта:
> ```bash
> chmod +x run.sh
> ./run.sh
> ```

## 1. Попередні вимоги

Для успішного запуску необхідно мати:
*   Встановлений **uv** ([інструкція з встановлення](https://github.com/astral-sh/uv))
*   Акаунт у **Pinecone** (API Key)
*   Акаунт у **Kaggle** (API Key для завантаження датасету)

## 2. Конфігурація (.env)

Створіть файл `.env` у кореневій директорії проекту. Наступні параметри є **обов'язковими**:

```env
# Pinecone (можна отримати в консолі pinecone.io)
PINECONE_API_KEY=your_pinecone_api_key_here

# Kaggle (потрібен для завантаження датасету arxiv-10k)
# Отримати в профілі Kaggle: Settings -> API -> Create New Token
KAGGLE_USERNAME=your_kaggle_username
KAGGLE_KEY=your_kaggle_api_key_here
```

## 3. Ручне виконання (якщо не використовуєте run.sh)

### Налаштування середовища

```bash
# Створення віртуального середовища
uv venv --python 3.12

# Активація середовища
source .venv/bin/activate

# Встановлення залежностей
uv pip install -r requirements.txt
```

### Послідовний запуск скриптів

1.  **Завантаження та підготовка даних**:
    ```bash
    uv run scripts/01_prepare_data.py
    ```

2.  **Генерація ембеддингів**:
    ```bash
    uv run scripts/02_embed.py
    ```

3.  **Завантаження у Pinecone**:
    ```bash
    uv run scripts/03_load_to_pinecone.py
    ```

4.  **Семантичний пошук**:
    ```bash
    uv run scripts/04_search.py
    ```

5.  **Чанкінг (Chunking)**:
    ```bash
    uv run scripts/05_chunking.py
    ```

6.  **Гібридний пошук (RRF)**:
    ```bash
    uv run scripts/06_hybrid_search.py
    ```

## 4. Очищення ресурсів

Оскільки Pinecone надає обмежену кількість безкоштовних індексів, після завершення роботи рекомендується видалити індекси через [Pinecone Console](https://app.pinecone.io/), щоб звільнити місце для нових проектів.
