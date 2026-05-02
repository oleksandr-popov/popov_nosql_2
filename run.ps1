# run.ps1 - Скрипт автоматизації для проекту Pinecone Vector Search (popov_nosql_2)

$ErrorActionPreference = "Stop"

# Функція для виводу заголовків
function Print-Header($title) {
    Write-Host "`n==============================================================================" -ForegroundColor Blue
    Write-Host ">>> $title" -ForegroundColor Blue
    Write-Host "==============================================================================" -ForegroundColor Blue
}

# Функція для перевірки статусу
function Check-Status($step) {
    if ($LASTEXITCODE -eq 0) {
        Write-Host "[УСПІХ] $step завершено." -ForegroundColor Green
    } else {
        Write-Error "[ПОМИЛКА] $step не вдалося. Зупинка виконання."
        exit 1
    }
}

# Перевірка наявності .env
if (-not (Test-Path ".env")) {
    Write-Host "[КРИТИЧНО] Файл .env не знайдено! Будь ласка, створіть його згідно з INSTRUCTIONS.md" -ForegroundColor Red
    exit 1
}

# 0.1. Перевірка середовища uv
Print-Header "0.1. Перевірка середовища uv"
Write-Host "Перевірка наявності uv..."
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "Команда uv не знайдена. Оновлюємо змінні середовища..." -ForegroundColor Yellow
    $env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")
    
    # Якщо після оновлення змінних uv все ще немає, запускаємо встановлення
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        Write-Host "uv все ще не знайдено. Запускаємо встановлення..." -ForegroundColor Yellow
        $installUvPath = Join-Path $PSScriptRoot "..\install_uv.ps1"
        if (Test-Path $installUvPath) {
            & $installUvPath
            # Ще раз оновлюємо змінні середовища після встановлення
            $env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")
        } else {
            Write-Host "Не знайдено скрипт $installUvPath. Встановіть uv вручну." -ForegroundColor Red
            exit 1
        }
    }
}

# 0.2 Створення віртуального середовища
if (-not (Test-Path ".venv")) {
    Write-Host "Створюємо віртуальне середовище..."
    uv venv --python 3.12
    Check-Status "Створення venv"
}

Write-Host "Встановлюємо залежності..."
uv pip install -r requirements.txt
Check-Status "Встановлення залежностей"

# 0.1 Підготовка датасету
Print-Header "0.2 Підготовка датасету (ArXiv)"
try {
    & ./download_arxiv.ps1
} catch {
    Write-Host "[ПОМИЛКА] Завантаження датасету не вдалося. Переконайтеся, що kaggle.json налаштовано правильно." -ForegroundColor Red
    exit 1
}

# 1. Підготовка даних
Print-Header "1. Підготовка даних (scripts/01_prepare_data.py)"
if (Test-Path "data/arxiv_subset.parquet") {
    Write-Host "Файл data/arxiv_subset.parquet вже існує. Пропускаємо етап." -ForegroundColor Yellow
} else {
    uv run scripts/01_prepare_data.py
    Check-Status "Підготовка даних"
}

# 2. Генерація ембеддингів
Print-Header "2. Генерація ембеддингів (scripts/02_embed.py)"
uv run scripts/02_embed.py
Check-Status "Генерація ембеддингів"

# 3. Завантаження у Pinecone
Print-Header "3. Завантаження у Pinecone (scripts/03_load_to_pinecone.py)"
uv run scripts/03_load_to_pinecone.py
Check-Status "Завантаження у Pinecone"

# 4. Базовий семантичний пошук
Print-Header "4. Семантичний пошук (scripts/04_search.py)"
uv run scripts/04_search.py
Check-Status "Семантичний пошук"

# 5. Демонстрація чанкінгу
Print-Header "5. Чанкінг та додаткові індекси (scripts/05_chunking.py)"
uv run scripts/05_chunking.py
Check-Status "Чанкінг"

# 6. Гібридний пошук (BM25 + Vector)
Print-Header "6. Гібридний пошук RRF (scripts/06_hybrid_search.py)"
uv run scripts/06_hybrid_search.py
Check-Status "Гібридний пошук"

Print-Header "Всі етапи успішно завершені!"
Write-Host "Ви можете перевірити створені індекси в Pinecone Console: https://app.pinecone.io/" -ForegroundColor Yellow
