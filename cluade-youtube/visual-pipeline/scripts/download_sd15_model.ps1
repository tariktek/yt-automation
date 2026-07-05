param(
    [string]$Url = "https://huggingface.co/Lykon/DreamShaper/resolve/main/DreamShaper_8_pruned.safetensors",
    [string]$FileName = "DreamShaper_8_pruned.safetensors"
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$ComfyRoot = Join-Path $ProjectRoot "tools\ComfyUI"
$Checkpoints = Join-Path $ComfyRoot "models\checkpoints"
$OutPath = Join-Path $Checkpoints $FileName

if (-not (Test-Path $Checkpoints)) {
    New-Item -ItemType Directory -Force -Path $Checkpoints | Out-Null
}

if (Test-Path $OutPath) {
    Write-Host "Model already exists: $OutPath"
    exit 0
}

Write-Host "Downloading model to $OutPath"
Write-Host "URL: $Url"

Invoke-WebRequest -Uri $Url -OutFile $OutPath

Write-Host "Downloaded: $OutPath"
