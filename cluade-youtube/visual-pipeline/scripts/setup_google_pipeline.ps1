$ErrorActionPreference = "Stop"

$ProjectRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$EnvExample = Join-Path $ProjectRoot "visual-pipeline\.env.example"
$EnvFile = Join-Path $ProjectRoot "visual-pipeline\.env"
$Requirements = Join-Path $ProjectRoot "visual-pipeline\requirements.txt"

python -m pip install -r $Requirements

if (-not (Test-Path $EnvFile)) {
    Copy-Item -Path $EnvExample -Destination $EnvFile
    Write-Host "Created $EnvFile"
    Write-Host "Open it and paste your GEMINI_API_KEY and FAL_AI_API_KEY values."
} else {
    Write-Host ".env already exists: $EnvFile"
}

python (Join-Path $ProjectRoot "visual-pipeline\scripts\extract_scene_prompts.py")

Write-Host ""
Write-Host "Visual pipeline is ready."
Write-Host "Gemini is used for transcript-to-prompt automation."
Write-Host "fal.ai is used for image/video generation."
Write-Host "Next command after adding API keys:"
Write-Host "python visual-pipeline\scripts\generate_fal_images.py --scene 1 --copies 1"
