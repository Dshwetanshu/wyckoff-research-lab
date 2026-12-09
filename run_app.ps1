$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$pythonPath = Join-Path $PSScriptRoot '.venv-win\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) {
    throw 'Create .venv-win and install requirements first. See README.md.'
}
& $pythonPath -m streamlit run app.py --server.address 127.0.0.1 --server.port 18780 @args
