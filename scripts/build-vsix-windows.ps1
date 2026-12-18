$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Manifest = Join-Path $Root "compiler\rust-frontend\Cargo.toml"
$TargetDir = Join-Path $Root "target\windows-release"
$Compiler = Join-Path $TargetDir "release\lx.exe"
$Destination = Join-Path $Root "vscode-lityx\bin\lx-native.exe"

if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    throw "Cargo is required on the maintainer build machine. Install Rust from https://rustup.rs/"
}

Write-Host "[Lityx] Building Windows Rust compiler..." -ForegroundColor Cyan
cargo build --release --manifest-path $Manifest --target-dir $TargetDir
if ($LASTEXITCODE -ne 0) { throw "Rust compiler build failed with exit code $LASTEXITCODE" }
if (-not (Test-Path $Compiler)) { throw "Expected compiler binary was not created: $Compiler" }

New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Destination) | Out-Null
Copy-Item -Force $Compiler $Destination

Write-Host "[Lityx] Packaging VSIX with bundled lx-native.exe..." -ForegroundColor Cyan
python (Join-Path $Root "scripts\package_vsix.py")
if ($LASTEXITCODE -ne 0) { throw "VSIX packaging failed with exit code $LASTEXITCODE" }

Write-Host "[Lityx] Release VSIX: $(Join-Path $Root 'lityx-lang-1.0.3.vsix')" -ForegroundColor Green
