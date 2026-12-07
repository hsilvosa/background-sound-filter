param(
    [string]$Version = "v0.2.0"
)

$ErrorActionPreference = "Stop"

$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
$root = Split-Path -Parent $PSScriptRoot
$appDir = Join-Path $root "app"
$distRoot = Join-Path $root "dist"
$stageDir = Join-Path $distRoot "VoiceClean-staging"
$distDir = Join-Path $distRoot "VoiceClean"
$verNum = $Version.TrimStart('v', 'V')

Write-Host "=== 1. Running cargo test --release ==="
Push-Location $appDir
try {
    cargo test --release
    if ($LASTEXITCODE -ne 0) { throw "cargo test failed" }

    Write-Host "`n=== 2. Building voiceclean.exe (--release) ==="
    cargo build --release
    if ($LASTEXITCODE -ne 0) { throw "cargo build failed" }
} finally {
    Pop-Location
}

Write-Host "`n=== 3. Packaging portable bundle ($Version) ==="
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
        throw "Required file not found: $p"
    }
}

Copy-Item -Force $exeSrc (Join-Path $stageDir "voiceclean.exe")
Copy-Item -Force $dllSrc (Join-Path $stageDir "deepfilter.dll")
Copy-Item -Force $mdlSrc (Join-Path $stageDir "DeepFilterNet3_onnx.tar.gz")
Copy-Item -Force $licSrc (Join-Path $stageDir "LICENSE")
Copy-Item -Force $notSrc (Join-Path $stageDir "THIRD_PARTY_NOTICES.md")
Copy-Item -Force $readmeSrc (Join-Path $stageDir "README.md")

$zipName = "VoiceClean-$Version-windows-x64.zip"
$zipPath = Join-Path $distRoot $zipName
Compress-Archive -Path (Join-Path $stageDir "*") -DestinationPath $zipPath -Force

$releaseFiles = @($zipPath)

# 4. Optional Inno Setup installer if ISCC.exe is installed locally
$issPath = Join-Path $root "installer\VoiceClean.iss"
$isccCandidates = @(
    (Get-Command "ISCC.exe" -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source -ErrorAction SilentlyContinue),
    "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
    "$env:ProgramFiles\Inno Setup 6\ISCC.exe",
    "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
) | Where-Object { $_ -and (Test-Path $_) }

$iscc = $isccCandidates | Select-Object -First 1
if ($iscc -and (Test-Path $issPath)) {
    Write-Host "`n=== 4. Building Windows installer via Inno Setup ==="
    & $iscc "/DMyAppVersion=$verNum" "/DSourceDir=$stageDir" "/O$distRoot" $issPath
    if ($LASTEXITCODE -ne 0) { throw "ISCC installer build failed" }
    $setupPath = Join-Path $distRoot "VoiceClean-v$verNum-setup-x64.exe"
    if (Test-Path $setupPath) {
        $releaseFiles += $setupPath
    }
} else {
    Write-Host "`n[INFO] Inno Setup (ISCC.exe) not found locally; skipped .exe installer (CI builds it on tag push)."
}

# 5. Generate SHA256SUMS.txt for all built release artifacts
$sumPath = Join-Path $distRoot "SHA256SUMS.txt"
$sumLines = @()
foreach ($f in $releaseFiles) {
    $hash = (Get-FileHash $f -Algorithm SHA256).Hash.ToLower()
    $fname = Split-Path -Leaf $f
    $sumLines += "$hash  $fname"
}
$sumLines | Set-Content -Path $sumPath -Encoding ASCII

$running = Get-Process -Name "voiceclean" -ErrorAction SilentlyContinue
if (-not $running) {
    if (Test-Path $distDir) {
        Remove-Item -Recurse -Force $distDir
    }
    Move-Item -Force $stageDir $distDir
    $activeBundle = $distDir
} else {
    Write-Host "[WARN] voiceclean.exe is currently running in dist\VoiceClean; new build left in dist\VoiceClean-staging."
    $activeBundle = $stageDir
}

Get-ChildItem $activeBundle | Select-Object Name, Length | Format-Table -AutoSize
Write-Host "Bundle ready : $activeBundle\voiceclean.exe"
foreach ($f in $releaseFiles) {
    Write-Host "Release file : $f"
}
Write-Host "SHA256SUMS   : $sumPath"
Get-Content $sumPath | Out-Host
