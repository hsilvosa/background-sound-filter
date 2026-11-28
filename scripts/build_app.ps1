$ErrorActionPreference = "Stop"

$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
$root = Split-Path -Parent $PSScriptRoot
$appDir = Join-Path $root "app"
$distRoot = Join-Path $root "dist"
$stageDir = Join-Path $distRoot "VoiceClean-staging"
$distDir = Join-Path $distRoot "VoiceClean"
$version = "v0.1.0"

Write-Host "=== 1. Ejecutando cargo test --release ==="
Push-Location $appDir
try {
    cargo test --release
    if ($LASTEXITCODE -ne 0) { throw "cargo test failed" }

    Write-Host "`n=== 2. Compilando voiceclean.exe (--release) ==="
    cargo build --release
    if ($LASTEXITCODE -ne 0) { throw "cargo build failed" }
} finally {
    Pop-Location
}

Write-Host "`n=== 3. Empaquetando bundle portable ==="
if (Test-Path $stageDir) {
    Remove-Item -Recurse -Force $stageDir
}
New-Item -ItemType Directory -Force -Path $stageDir | Out-Null

$exeSrc = Join-Path $appDir "target\release\voiceclean.exe"
$slimDir = Join-Path $root ".venv\Lib\site-packages\deepfilternet_slim"
$dllSrc = Join-Path $slimDir "_native\deepfilter.dll"
$mdlSrc = Join-Path $slimDir "_models\DeepFilterNet3_onnx.tar.gz"
$licSrc = Join-Path $root "LICENSE"
$notSrc = Join-Path $root "THIRD_PARTY_NOTICES.md"
$readmeSrc = Join-Path $root "README.md"

foreach ($p in @($exeSrc, $dllSrc, $mdlSrc, $licSrc, $notSrc, $readmeSrc)) {
    if (-not (Test-Path $p)) {
        throw "No se encontro archivo requerido: $p"
    }
}

Copy-Item -Force $exeSrc (Join-Path $stageDir "voiceclean.exe")
Copy-Item -Force $dllSrc (Join-Path $stageDir "deepfilter.dll")
Copy-Item -Force $mdlSrc (Join-Path $stageDir "DeepFilterNet3_onnx.tar.gz")
Copy-Item -Force $licSrc (Join-Path $stageDir "LICENSE")
Copy-Item -Force $notSrc (Join-Path $stageDir "THIRD_PARTY_NOTICES.md")
Copy-Item -Force $readmeSrc (Join-Path $stageDir "README.md")

$zipPath = Join-Path $distRoot "VoiceClean-$version-windows-x64.zip"
$sumPath = Join-Path $distRoot "SHA256SUMS.txt"
Compress-Archive -Path (Join-Path $stageDir "*") -DestinationPath $zipPath -Force
$hash = (Get-FileHash $zipPath -Algorithm SHA256).Hash.ToLower()
"$hash  VoiceClean-$version-windows-x64.zip" | Set-Content -Path $sumPath -Encoding ASCII

$running = Get-Process -Name "voiceclean" -ErrorAction SilentlyContinue
if (-not $running) {
    if (Test-Path $distDir) {
        Remove-Item -Recurse -Force $distDir
    }
    Move-Item -Force $stageDir $distDir
    $activeBundle = $distDir
} else {
    Write-Host "[AVISO] voiceclean.exe esta en ejecucion en dist\VoiceClean; nuevo build dejado en dist\VoiceClean-staging."
    $activeBundle = $stageDir
}

Get-ChildItem $activeBundle | Select-Object Name, Length | Format-Table -AutoSize
Write-Host "Bundle listo : $activeBundle\voiceclean.exe"
Write-Host "Release ZIP  : $zipPath"
Write-Host "SHA256SUMS   : $sumPath ($hash)"
