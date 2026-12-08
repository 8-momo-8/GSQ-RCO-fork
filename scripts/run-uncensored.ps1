# Run the GSQ-RCO Uncensored model with gufo
# This script starts the server with the uncensored model

param(
    [string]$ModelDir = "$env:LOCALAPPDATA\GSQ-Uncensored\models",
    [string]$CacheDir = "$env:LOCALAPPDATA\GSQ-Uncensored\cache",
    [int]$Port = 8089,
    [string]$ModelName = "qwen4-gsq-uncensored"
)

$ErrorActionPreference = 'Stop'

$GufoExe = "C:\Users\moiem\Documents\new_engine\gufo-main\build\windows-release\gufo.exe"

# Check if files exist
$modelFile = Join-Path $ModelDir "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
$ngramFile = Join-Path $ModelDir "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf"
$mmprojFile = Join-Path $ModelDir "mmproj-F16.gguf"
$dflashFile = Join-Path $ModelDir "dflash2-q4_0-sel4.pack"
$cvecFile = Join-Path $ModelDir "qwen4-35b-a3b-cvec-nht.gguf"

if (-not (Test-Path $modelFile)) {
    Write-Host "ERROR: Model file not found: $modelFile"
    Write-Host "Run setup-uncensored.ps1 first to download the model."
    exit 1
}

if (-not (Test-Path $ngramFile)) {
    Write-Host "ERROR: N-gram table (shard 2) not found: $ngramFile"
    Write-Host "Run setup-uncensored.ps1 first to set up the n-gram table."
    exit 1
}

Write-Host "=== Starting GSQ-RCO Uncensored Server ==="
Write-Host "Model: $modelFile"
Write-Host "Port: $Port"
Write-Host "Model name: $ModelName"
Write-Host ""

# Create cache directory
New-Item -ItemType Directory -Force -Path $CacheDir | Out-Null

# Build arguments
$args = @(
    'serve', 'llm',
    '-m', $modelFile,
    '--mmproj', $mmprojFile,
    '-p', "$Port",
    '-i', '127.0.0.1',
    '-j', '3',
    '-c', '786432',
    '--cache-disk', $CacheDir,
    '--cache-disk-bytes', '75161927680',
    '--max-request-bytes', '134217728',
    '--reasoning-effort', 'xhigh',
    '--speculative', 'dflash2',
    '--dflash-model', $dflashFile,
    '--served-model-name', $ModelName
)

# Add control vector if present
if (Test-Path $cvecFile) {
    $args += @('--control-vector', $cvecFile)
    Write-Host "Control vector: $cvecFile"
}

Write-Host "Command:"
Write-Host "  gufo.exe $($args -join ' ')"
Write-Host ""

# Start server
& $GufoExe @args
