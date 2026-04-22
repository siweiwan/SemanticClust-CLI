@echo off
cd /d "%~dp0"

for /f "tokens=2 delims==" %%i in ('findstr /c:"version" pyproject.toml') do set VERSION=%%i
set VERSION=%VERSION:"=%
set VERSION=%VERSION: =%

uv run python -m PyInstaller --onefile --name "SemanticClust-CLI-%VERSION%.exe" main.py

echo Build complete: dist\SemanticClust-CLI.%VERSION%.exe