$ErrorActionPreference = "Stop"

$ProjectRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$VendorDir = Join-Path $ProjectRoot "visual-pipeline\.vendor"
$CacheDir = Join-Path $ProjectRoot "visual-pipeline\.hf-cache"

New-Item -ItemType Directory -Force -Path $VendorDir | Out-Null
New-Item -ItemType Directory -Force -Path $CacheDir | Out-Null

$env:HF_HOME = $CacheDir
$env:HF_HUB_CACHE = Join-Path $CacheDir "hub"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"

Write-Host "Installing local voice dependencies into $VendorDir"
python -m pip install --target $VendorDir chatterbox-tts

Write-Host "Installing Windows runtime helpers"
python -m pip install --target $VendorDir onnxruntime "setuptools<81"

Write-Host ""
Write-Host "Local Chatterbox voice setup is ready."
Write-Host "Smoke test:"
Write-Host "python visual-pipeline\scripts\generate_chatterbox_voice.py --engine turbo --device auto --dry-run"
