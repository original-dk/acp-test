$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:UV_CACHE_DIR = "$PWD\.uv-cache"
$env:UV_PYTHON_INSTALL_DIR = "$PWD\.uv-python"
uv run acp-stairs scene
if ($LASTEXITCODE -ne 0) { throw "Scene generation failed" }
uv run acp-stairs fixture
if ($LASTEXITCODE -ne 0) { throw "Fixture generation failed" }
uv run acp-stairs train --motion data/processed/standing_fixture.npz --iterations 3 --num-envs 2 --allow-synthetic
if ($LASTEXITCODE -ne 0) { throw "PPO smoke check failed" }
$latestRun = Get-ChildItem output/runs -Directory | Sort-Object Name -Descending | Select-Object -First 1
uv run acp-stairs evaluate "$($latestRun.FullName)/checkpoint.pt" --episodes 1 --video output/evaluation.mp4
if ($LASTEXITCODE -ne 0) { throw "Evaluation failed" }
Write-Output "Synthetic standing pipeline completed. This does not measure stair-climbing performance."
