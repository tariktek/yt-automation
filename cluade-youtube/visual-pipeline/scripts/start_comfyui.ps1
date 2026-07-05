param(
    [string]$HostName = "127.0.0.1",
    [int]$Port = 8188,
    [switch]$Cpu,
    [switch]$LowVram
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$ComfyRoot = Join-Path $ProjectRoot "tools\ComfyUI"
$PythonExe = Join-Path $ProjectRoot "visual-pipeline\.venv\Scripts\python.exe"

if (-not (Test-Path $ComfyRoot)) {
    throw "ComfyUI not found at $ComfyRoot. Run visual-pipeline\scripts\install_comfyui.ps1 first."
}

if (-not (Test-Path $PythonExe)) {
    throw "Python venv not found at $PythonExe. Run visual-pipeline\scripts\install_comfyui.ps1 first."
}

$ArgsList = @("main.py", "--listen", $HostName, "--port", "$Port")

if ($Cpu) {
    $ArgsList += "--cpu"
}

if ($LowVram) {
    $ArgsList += "--lowvram"
}

Write-Host "Starting ComfyUI at http://${HostName}:$Port"
Write-Host "Mode:" $(if ($Cpu) { "CPU" } elseif ($LowVram) { "GPU low VRAM" } else { "default" })

& $PythonExe $ArgsList
