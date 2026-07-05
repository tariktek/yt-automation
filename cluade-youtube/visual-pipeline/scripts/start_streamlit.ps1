$ErrorActionPreference = "Stop"

$ProjectRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $ProjectRoot

$VenvPython = Join-Path $ProjectRoot "visual-pipeline\.venv\Scripts\python.exe"

if (Test-Path $VenvPython) {
    & $VenvPython -m streamlit run visual-pipeline\streamlit_app.py --server.port 8501 --server.address 127.0.0.1 --server.headless true
} else {
    python -m streamlit run visual-pipeline\streamlit_app.py --server.port 8501 --server.address 127.0.0.1 --server.headless true
}
