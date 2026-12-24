$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Manifest = Join-Path $Root "compiler\rust-frontend\Cargo.toml"
$TargetDir = Join-Path $Root "target\ligame3d"
$BuiltCompiler = Join-Path $TargetDir "release\lx.exe"
$BundledCompiler = Join-Path $Root "vscode-lityx\bin\lx-native.exe"

Write-Host "[Lityx] Building the updated Rust compiler..."
cargo build --release --manifest-path $Manifest --target-dir $TargetDir
if ($LASTEXITCODE -ne 0) { throw "Rust compiler build failed." }
if (!(Test-Path $BuiltCompiler)) { throw "Compiler output not found: $BuiltCompiler" }
Copy-Item -Force $BuiltCompiler $BundledCompiler
Write-Host "[Lityx] Updated embedded compiler: $BundledCompiler"
Write-Host "[Lityx] The compiler will rebuild the C++ runtime because its runtime revision changed."
Write-Host "[Lityx] Next: .\vscode-lityx\bin\lx.cmd build .\examples\src\main\game.lx"
