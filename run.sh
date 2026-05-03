#!/bin/bash

# ==============================================================================
# Скрипт автоматизації для проекту Pinecone Vector Search (popov_nosql_2)
# ==============================================================================

# Зупиняємо скрипт при першій помилці
set -e

# Кольори для терміналу
RED='\033[0;31m'
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Функція для виводу заголовків
print_header() {
    echo -e "\n${BLUE}==============================================================================${NC}"
    echo -e "${BLUE}>>> $1${NC}"
    echo -e "${BLUE}==============================================================================${NC}"
}

# Функція для перевірки статусу останньої команди
check_status() {
    if [ $? -eq 0 ]; then
        echo -e "${GREEN}[УСПІХ] $1 завершено.${NC}"
    else
        echo -e "${RED}[ПОМИЛКА] $1 не вдалося. Зупинка виконання.${NC}"
        exit 1
    fi
}

# Перевірка наявності .env
if [ ! -f ".env" ]; then
    echo -e "${RED}[КРИТИЧНО] Файл .env не знайдено! Будь ласка, створіть його згідно з INSTRUCTIONS.md${NC}"
    exit 1
fi

# Перевірка наявності uv
if ! command -v uv >/dev/null 2>&1; then
    echo -e "${RED}[ПОМИЛКА] uv не знайдено. Будь ласка, встановіть його: https://github.com/astral-sh/uv${NC}"
    exit 1
fi

# 0. Перевірка/створення віртуального середовища
print_header "0. Перевірка середовища uv"
if [ ! -d ".venv" ]; then
    echo "Створюємо віртуальне середовище..."
    uv venv --python 3.12
    check_status "Створення venv"
fi

echo "Встановлюємо залежності..."
uv pip install -r requirements.txt
check_status "Встановлення залежностей"

# 0.1 Підготовка датасету
print_header "0.1 Підготовка датасету (ArXiv)"
if ! (command -v kaggle >/dev/null 2>&1 || uv run kaggle --version >/dev/null 2>&1); then
    echo -e "${YELLOW}Kaggle CLI не знайдено. Спроба встановлення...${NC}"
    if uv pip install kaggle; then
        echo -e "${GREEN}Kaggle CLI успішно встановлено.${NC}"
    else
        echo -e "${RED}[ПОМИЛКА] Не вдалося встановити Kaggle CLI. Зупинка виконання.${NC}"
        exit 1
    fi
fi

# Запуск завантаження (використовуємо uv run для доступу до встановленого CLI)
uv run bash download_arxiv.sh

# 1. Підготовка даних
print_header "1. Підготовка даних (scripts/01_prepare_data.py)"
if [ -f "data/arxiv_subset.parquet" ]; then
    echo -e "${YELLOW}Файл data/arxiv_subset.parquet вже існує. Пропускаємо етап.${NC}"
else
    uv run scripts/01_prepare_data.py
    check_status "Підготовка даних"
fi

# 2. Генерація ембеддингів
print_header "2. Генерація ембеддингів (scripts/02_embed.py)"
uv run scripts/02_embed.py
check_status "Генерація ембеддингів"

# 3. Завантаження у Pinecone
print_header "3. Завантаження у Pinecone (scripts/03_load_to_pinecone.py)"
uv run scripts/03_load_to_pinecone.py
check_status "Завантаження у Pinecone"

# 4. Базовий семантичний пошук
print_header "4. Семантичний пошук (scripts/04_search.py)"
uv run scripts/04_search.py
check_status "Семантичний пошук"

# 5. Демонстрація чанкінгу
print_header "5. Чанкінг та додаткові індекси (scripts/05_chunking.py)"
uv run scripts/05_chunking.py
check_status "Чанкінг"

# 6. Гібридний пошук (BM25 + Vector)
print_header "6. Гібридний пошук RRF (scripts/06_hybrid_search.py)"
uv run scripts/06_hybrid_search.py
check_status "Гібридний пошук"

print_header "Всі етапи успішно завершені!"
echo -e "${YELLOW}Ви можете перевірити створені індекси в Pinecone Console: https://app.pinecone.io/${NC}"
