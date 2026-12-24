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

$FastVmSrc = Join-Path $Root "compiler\cpp-vm\lityx_fast_vm.cpp"
$FastVmDst = Join-Path $Root "vscode-lityx\bin\lx-fast.exe"
$Cxx = $null
if (Get-Command clang++ -ErrorAction SilentlyContinue) { $Cxx = "clang++" }
elseif (Get-Command g++ -ErrorAction SilentlyContinue) { $Cxx = "g++" }
if ($Cxx -and (Test-Path $FastVmSrc)) {
    Write-Host "[Lityx] Building ~4ms native C++ Fast-VM (lx-fast.exe) with $Cxx..." -ForegroundColor Cyan
    & $Cxx -std=c++17 -O2 -DNOMINMAX -static-libgcc -static-libstdc++ $FastVmSrc -o $FastVmDst -lgdi32 -luser32 -lws2_32
    if ($LASTEXITCODE -ne 0) { Write-Warning "lx-fast.exe build failed; users can run 'lx setup' locally." }
} else {
    Write-Warning "No C++ compiler (clang++/g++) found; skipping bundled lx-fast.exe."
}

Write-Host "[Lityx] Packaging VSIX with bundled native binaries..." -ForegroundColor Cyan
python (Join-Path $Root "scripts\package_vsix.py")
if ($LASTEXITCODE -ne 0) { throw "VSIX packaging failed with exit code $LASTEXITCODE" }

Write-Host "[Lityx] Release VSIX: $(Join-Path $Root 'Lityx-20.0.0.vsix')" -ForegroundColor Green
