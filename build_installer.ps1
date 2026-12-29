<#
.SYNOPSIS
  Build CorpusBuilder PyInstaller bundle and Windows Installer .exe (CUDA GPU edition).
#>
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "==> Step 1: Building PyInstaller bundle (dist\CorpusBuilder)..." -ForegroundColor Cyan
.\.venv\Scripts\python.exe -m PyInstaller --noconfirm --clean build_config\corpusbuilder.spec

$iscc = @(
    "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe",
    "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
    "C:\Program Files\Inno Setup 6\ISCC.exe"
) | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $iscc) {
    $iscc = (Get-Command iscc -ErrorAction SilentlyContinue).Source
}
if (-not $iscc -or -not (Test-Path $iscc)) {
    throw "Inno Setup 6 (ISCC.exe) not found. Install via: winget install JRSoftware.InnoSetup"
}

Write-Host "==> Step 2: Building Windows Installer .exe (installer_out\)..." -ForegroundColor Cyan
& $iscc "build_config\corpusbuilder.iss"

Write-Host "==> Done! Output files in installer_out\:" -ForegroundColor Green
Get-ChildItem installer_out | Select-Object Name, @{N='SizeMB';E={[math]::Round($_.Length/1MB,1)}}
