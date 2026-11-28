$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:UV_CACHE_DIR = "$PWD\.uv-cache"
$env:UV_PYTHON_INSTALL_DIR = "$PWD\.uv-python"
uv run acp-stairs scene
if ($LASTEXITCODE -ne 0) { throw "Scene generation failed" }
uv run acp-stairs play-csv data/raw/CMU__83__83_35_stageii.csv --fps 30 --loop
