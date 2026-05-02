# install_uv.ps1
# Цей скрипт завантажує та встановлює uv (швидкий менеджер пакетів Python) на Windows

Write-Host "Розпочинаємо встановлення uv..." -ForegroundColor Cyan

# Виконуємо офіційний скрипт встановлення від Astral
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

Write-Host "Встановлення завершено!" -ForegroundColor Green

# Оновлюємо змінні середовища для поточного сеансу PowerShell, щоб uv був доступний одразу
$env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")

Write-Host "Змінні середовища оновлено. Перевіряємо версію uv:" -ForegroundColor Cyan
uv --version
