# Download and setup the alesha-pro GSQ-RCO Uncensored model
# This script downloads all required files and sets up the model for gufo

param(
    [string]$ModelDir = "$env:LOCALAPPDATA\GSQ-Uncensored\models",
    [string]$CacheDir = "$env:LOCALAPPDATA\GSQ-Uncensored\cache",
    [switch]$SkipDownload
)

$ErrorActionPreference = 'Stop'

$Repo = "alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF"
$Revision = "59f77ab10d7e4ff89294806b0c9d2ca3ab705487"

# Files to download
$Files = @(
    "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
    "ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf",
    "mmproj-F16.gguf",
    "qwen4-35b-a3b-cvec-nht.gguf",
    "dflash2-q4_0-sel4.pack",
    "expert-profile-40x256.bin"
)

function Download-File {
    param([string]$Path, [string]$Dest)
    
    if (Test-Path $Dest) {
        $size = [math]::Round((Get-Item $Dest).Length / 1GB, 1)
        if ($size -gt 0.1) {
            Write-Host "  [SKIP] $Path ($size GB) - already exists"
            return
        }
    }
    
    $url = "https://huggingface.co/$Repo/resolve/$Revision/$Path"
    Write-Host "  [DOWNLOAD] $Path"
    Write-Host "    URL: $url"
    Write-Host "    Dest: $Dest"
    
    $dir = Split-Path $Dest
    if (-not (Test-Path $dir)) {
        New-Item -ItemType Directory -Force -Path $dir | Out-Null
    }
    
    # Use aria2c with 16 parallel connections - much faster than curl/BITS
    # aria2c supports resume, parallel downloads, and is very efficient
    $ariaArgs = @(
        "-x", "16",  # 16 connections per server
        "-s", "16",  # 16 segments
        "-k", "1M",  # 1MB minimum size for splitting
        "-o", (Split-Path $Dest -Leaf),
        "-d", $dir,
        $url
    )
    
    Write-Host "  Using aria2c with 16 parallel connections..."
    & aria2c @ariaArgs
    
    if (Test-Path $Dest) {
        $size = [math]::Round((Get-Item $Dest).Length / 1GB, 1)
        Write-Host "  [OK] Downloaded $size GB"
    } else {
        Write-Host "  [ERROR] Download failed"
    }
}

Write-Host "=== GSQ-RCO Uncensored Model Setup ==="
Write-Host ""
Write-Host "Repository: $Repo"
Write-Host "Revision: $Revision"
Write-Host "Target: $ModelDir"
Write-Host ""

# Create directories
New-Item -ItemType Directory -Force -Path $ModelDir | Out-Null
New-Item -ItemType Directory -Force -Path $CacheDir | Out-Null

if (-not $SkipDownload) {
    Write-Host "1. Downloading model files..."
    foreach ($file in $Files) {
        $dest = Join-Path $ModelDir (Split-Path $file -Leaf)
        Download-File -Path $file -Dest $dest
    }
}

Write-Host ""
Write-Host "2. Setting up n-gram table as shard 2..."
$ngramSrc = Join-Path $ModelDir "Qwen4-35B-A3B-ngram-IQ4_NL.gguf"
$ngramDest = Join-Path $ModelDir "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf"

if (Test-Path $ngramSrc) {
    if (-not (Test-Path $ngramDest)) {
        Copy-Item $ngramSrc $ngramDest
        Write-Host "  [OK] Copied n-gram table to shard 2 name"
    } else {
        Write-Host "  [SKIP] Shard 2 already exists"
    }
} else {
    Write-Host "  [WARN] N-gram table not found"
}

Write-Host ""
Write-Host "3. Verifying files..."
$required = @(
    "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
    "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf",
    "mmproj-F16.gguf",
    "qwen4-35b-a3b-cvec-nht.gguf",
    "dflash2-q4_0-sel4.pack",
    "expert-profile-40x256.bin"
)

$allPresent = $true
foreach ($file in $required) {
    $path = Join-Path $ModelDir $file
    if (Test-Path $path) {
        $size = [math]::Round((Get-Item $path).Length / 1GB, 1)
        Write-Host "  [OK] $file ($size GB)"
    } else {
        Write-Host "  [MISSING] $file"
        $allPresent = $false
    }
}

Write-Host ""
if ($allPresent) {
    Write-Host "=== Setup Complete ==="
    Write-Host ""
    Write-Host "Run command:"
    Write-Host "  .\build\windows-release\gufo.exe serve llm"
    Write-Host "    -m `"$ModelDir\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`""
    Write-Host "    --mmproj `"$ModelDir\mmproj-F16.gguf`""
    Write-Host "    -p 8089 -i 127.0.0.1 -j 3 -c 786432"
    Write-Host "    --cache-disk `"$CacheDir`" --cache-disk-bytes 75161927680"
    Write-Host "    --reasoning-effort xhigh"
    Write-Host "    --speculative dflash2 --dflash-model `"$ModelDir\dflash2-q4_0-sel4.pack`""
    Write-Host "    --served-model-name qwen4-gsq-uncensored"
} else {
    Write-Host "=== Setup Incomplete ==="
    Write-Host "Some files are missing. Run the script again to download them."
}
