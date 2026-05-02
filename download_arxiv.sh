#!/bin/bash
# download_arxiv.sh

# Зупиняємо скрипт при помилках
set -e

echo "Оновлення Kaggle CLI до останньої версії..."
uv pip install --upgrade kaggle

echo "Перевірка датасету ArXiv..."
if [ -f "data/arxiv-metadata-oai-snapshot.json" ]; then
    echo "Датасет вже існує у папці data/."
else
    echo "Датасет не знайдено. Завантаження з Kaggle..."
    
    # Перевірка наявності конфігурації kaggle.json
    KAGGLE_CONFIG="$HOME/.kaggle/kaggle.json"
    if [ ! -f "$KAGGLE_CONFIG" ]; then
      echo "Помилка: Не знайдено файл конфігурації Kaggle за шляхом $KAGGLE_CONFIG"
      echo "Будь ласка, завантажте kaggle.json з вашого профілю Kaggle та розмістіть його у папці .kaggle"
      exit 1
    fi

    kaggle datasets download -d Cornell-University/arxiv
    
    echo "Розпакування у папку data/..."
    mkdir -p data
    
    if command -v unzip >/dev/null 2>&1; then
        unzip -o arxiv.zip -d data/
    else
        echo "Попередження: unzip не знайдено. Спроба використати python для розпакування..."
        python -m zipfile -e arxiv.zip data/
    fi
    
    rm arxiv.zip
    echo "Завантаження та розпакування завершено."
fi
