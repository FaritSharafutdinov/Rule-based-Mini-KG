$ErrorActionPreference = "Stop"

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
  throw "Python was not found on PATH. Install Python 3.11+ and ensure it is added to PATH."
}

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m spacy download en_core_web_sm

python run_pipeline.py
python poster\make_poster.py

Write-Host "Done. Check artifacts/ and poster/poster.pdf"

