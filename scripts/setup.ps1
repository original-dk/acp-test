$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:UV_CACHE_DIR = "$PWD\.uv-cache"
$env:UV_PYTHON_INSTALL_DIR = "$PWD\.uv-python"
uv sync
if ($LASTEXITCODE -ne 0) { throw "uv sync failed" }
if (-not (Test-Path third_party/mujoco_menagerie/.git)) {
    git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git third_party/mujoco_menagerie
    if ($LASTEXITCODE -ne 0) { throw "model clone failed" }
}
git -C third_party/mujoco_menagerie sparse-checkout set unitree_g1
if ($LASTEXITCODE -ne 0) { throw "model checkout failed" }
git -C third_party/mujoco_menagerie fetch --depth 1 origin 79a68d43c43bf2a2b281495be4c0fe7759506db2
if ($LASTEXITCODE -ne 0) { throw "pinned model fetch failed" }
git -C third_party/mujoco_menagerie checkout --detach 79a68d43c43bf2a2b281495be4c0fe7759506db2
if ($LASTEXITCODE -ne 0) { throw "pinned model checkout failed" }
uv run acp-stairs scene
