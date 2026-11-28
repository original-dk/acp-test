param(
    [string]$Device = "cpu",
    [int]$NumEnvs = 8,
    [int]$Iterations = 100,
    [string]$ReadableMimicRoot = "D:/pycharm_project/readable-mimic",
    [string]$Resume = ""
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONPATH = "$PWD/src"
$env:QD_NUM_THREADS = '2'
# Reuse the existing environment without changing readable-mimic or its data.
$genesisPython = Join-Path $ReadableMimicRoot ".venv-genesis/Scripts/python.exe"
if (-not (Test-Path $genesisPython)) { throw "Genesis interpreter missing; see docs/genesis.md for uv setup" }
& $genesisPython -m acp_stairs.genesis_train prepare --readable-mimic-root $ReadableMimicRoot
if ($LASTEXITCODE -ne 0) { throw "Reference preparation failed" }
$trainArgs = @('-u', '-m', 'acp_stairs.genesis_train', 'train', '--device', $Device,
    '--num-envs', $NumEnvs, '--iterations', $Iterations, '--readable-mimic-root', $ReadableMimicRoot)
if ($Resume) { $trainArgs += @('--resume', $Resume) }
& $genesisPython @trainArgs
if ($LASTEXITCODE -ne 0) { throw "Genesis training failed" }
