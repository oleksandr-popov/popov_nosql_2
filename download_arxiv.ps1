# download_arxiv.ps1

$ErrorActionPreference = "Stop"

Write-Host "Оновлення Kaggle CLI до останньої версії..."
uv pip install --upgrade kaggle

Write-Host "Перевірка датасету ArXiv..."
$targetFile = "data/arxiv-metadata-oai-snapshot.json"

if (Test-Path $targetFile) {
    Write-Host "Датасет вже існує у папці data/."
} else {
    Write-Host "Датасет не знайдено. Завантаження з Kaggle..."
    
    # Перевірка наявності конфігурації kaggle.json
    $kaggleConfig = Join-Path $HOME ".kaggle\kaggle.json"
    if (-not (Test-Path $kaggleConfig)) {
        Write-Error "Не знайдено файл конфігурації Kaggle за шляхом $kaggleConfig. Будь ласка, завантажте kaggle.json з вашого профілю Kaggle."
    }

    uv run kaggle datasets download -d Cornell-University/arxiv

    
    Write-Host "Розпакування у папку data/..."
    if (-not (Test-Path "data")) {
        New-Item -ItemType Directory -Path "data" | Out-Null
    }
    
    Expand-Archive -Path "arxiv.zip" -DestinationPath "data" -Force
    Remove-Item "arxiv.zip"
    
    Write-Host "Завантаження та розпакування завершено."
}
