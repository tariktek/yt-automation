param(
    [switch]$CpuOnly = $true
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$ToolsDir = Join-Path $ProjectRoot "tools"
$ComfyRoot = Join-Path $ToolsDir "ComfyUI"
$VenvDir = Join-Path $ProjectRoot "visual-pipeline\.venv"
$PythonExe = Join-Path $VenvDir "Scripts\python.exe"

New-Item -ItemType Directory -Force -Path $ToolsDir | Out-Null

if (-not (Test-Path $ComfyRoot)) {
    git clone https://github.com/comfyanonymous/ComfyUI.git $ComfyRoot
} else {
    Write-Host "ComfyUI already exists at $ComfyRoot"
}

if (-not (Test-Path $PythonExe)) {
    python -m venv $VenvDir
}

& $PythonExe -m pip install --upgrade pip

if ($CpuOnly) {
    & $PythonExe -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
} else {
    Write-Host "GPU install requested. Make sure your NVIDIA driver supports the selected CUDA runtime."
    & $PythonExe -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
}

& $PythonExe -m pip install -r (Join-Path $ComfyRoot "requirements.txt")
& $PythonExe -m pip install -r (Join-Path $ProjectRoot "visual-pipeline\requirements.txt")

$Checkpoints = Join-Path $ComfyRoot "models\checkpoints"
New-Item -ItemType Directory -Force -Path $Checkpoints | Out-Null

Write-Host ""
Write-Host "ComfyUI installed."
Write-Host "Checkpoint folder: $Checkpoints"
Write-Host "Next: download a model with visual-pipeline\scripts\download_sd15_model.ps1"
