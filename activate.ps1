# Dot-source this file to use PaperRAG from the current PowerShell session.
$paperRagPythonEnvironment = Join-Path $PSScriptRoot '.conda'
$paperRagOcrEnvironment = Join-Path $PSScriptRoot '.ocr'

if (-not (Test-Path -LiteralPath (Join-Path $paperRagPythonEnvironment 'python.exe'))) {
    throw "PaperRAG Python environment is missing at $paperRagPythonEnvironment"
}

$paperRagBins = @(
    $paperRagPythonEnvironment
    (Join-Path $paperRagPythonEnvironment 'Scripts')
    (Join-Path $paperRagPythonEnvironment 'Library/bin')
)
$paperRagOcrBin = Join-Path $paperRagOcrEnvironment 'Library/bin'
if (Test-Path -LiteralPath (Join-Path $paperRagOcrBin 'tesseract.exe')) {
    $paperRagBins += $paperRagOcrBin
    $env:TESSDATA_PREFIX = Join-Path $paperRagOcrEnvironment 'share/tessdata'
}
$paperRagPreviousBins = $env:Path -split ';' | Where-Object { $_ -and $_ -notin $paperRagBins }
$env:Path = ($paperRagBins + $paperRagPreviousBins) -join ';'
$env:HF_HOME = Join-Path $PSScriptRoot 'models/huggingface'
$env:HF_HUB_CACHE = Join-Path $env:HF_HOME 'hub'
$env:LLAMA_INDEX_CACHE_DIR = $env:HF_HUB_CACHE
$env:NLTK_DATA = Join-Path $PSScriptRoot 'models/nltk_data'
