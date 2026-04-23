#!/bin/bash
# Build script for SemanticClust-CLI

set -e

cd "$(dirname "$0")"

# Get version from pyproject.toml
VERSION=$(grep -E "^version\s*=" pyproject.toml | cut -d'"' -f2)

uv run python -m PyInstaller --onefile --name "SemanticClust-CLI-${VERSION}.exe" main.py

echo "Build complete: dist/SemanticClust-CLI-${VERSION}.exe"