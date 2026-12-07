<#
.SYNOPSIS
    Package Parallel Warehouse releases for Windows and Linux.
.DESCRIPTION
    On Windows: builds C engines, bundles the app with PyInstaller (if app/main.py exists),
    and creates dist/WarehouseSim-win64.zip.
    On Linux (via pwsh): builds C engines and creates a portable dist/WarehouseSim-linux.tar.gz
    with a launch script.
#>
[CmdletBinding()]
param(
    [ValidateSet("Release", "Debug")]
    [string]$Configuration = "Release"
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$DistDir = Join-Path $RepoRoot "dist"
$PyInstallerWork = Join-Path $RepoRoot "build_pyinstaller"

New-Item -ItemType Directory -Force -Path $DistDir | Out-Null

if ($IsWindows -or $env:OS -eq "Windows_NT") {
    Write-Host "[package.ps1] Building Windows C engines..."
    & (Join-Path $PSScriptRoot "build.ps1") -Configuration $Configuration
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    $StageDir = Join-Path $DistDir "WarehouseSim-win64"
    if (Test-Path $StageDir) { Remove-Item -Recurse -Force $StageDir }
    New-Item -ItemType Directory -Force -Path $StageDir | Out-Null

    $EngineBinDir = Join-Path $StageDir "engine\build\$Configuration"
    New-Item -ItemType Directory -Force -Path $EngineBinDir | Out-Null
    $BuiltDir = Join-Path $RepoRoot "engine\build\$Configuration"
    if (-not (Test-Path $BuiltDir)) {
        $BuiltDir = Join-Path $RepoRoot "engine\build"
    }
    Copy-Item -Path (Join-Path $BuiltDir "*.exe") -Destination $EngineBinDir -ErrorAction SilentlyContinue

    # Bundle MinGW OpenMP runtime DLLs next to engine_omp.exe so shared zips work on any PC
    $gccCmd = Get-Command gcc -ErrorAction SilentlyContinue
    if ($gccCmd) {
        $gccBinDir = Split-Path -Parent $gccCmd.Source
        foreach ($dll in @("libgomp-1.dll", "libwinpthread-1.dll", "libgcc_s_seh-1.dll", "libdl.dll")) {
            $dllPath = Join-Path $gccBinDir $dll
            if (Test-Path $dllPath) {
                Copy-Item -Path $dllPath -Destination $EngineBinDir -Force
            }
        }
    }

    $EntryScript = Join-Path $RepoRoot "app\main.py"
    if (Test-Path $EntryScript) {
        Write-Host "[package.ps1] Running PyInstaller..."
        $pyiArgs = @(
            "--noconfirm",
            "--clean",
            "--onedir",
            "--name", "WarehouseSim",
            "--paths", $RepoRoot,
            "--distpath", $DistDir,
            "--workpath", $PyInstallerWork,
            "--specpath", $PyInstallerWork,
            "--add-data", "$EngineBinDir;engine/build/$Configuration",
            $EntryScript
        )
        & pyinstaller @pyiArgs
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

        $BundleDir = Join-Path $DistDir "WarehouseSim"
        $ZipPath = Join-Path $DistDir "WarehouseSim-win64.zip"
        if (Test-Path $ZipPath) { Remove-Item -Force $ZipPath }
        $ProgressPreference = "SilentlyContinue"
        Compress-Archive -Path "$BundleDir\*" -DestinationPath $ZipPath
        Write-Host "[package.ps1] Created $ZipPath"
    } else {
        Write-Warning "app/main.py not found; packaging engine binaries + app/ sources instead."
        Copy-Item -Recurse -Force (Join-Path $RepoRoot "app") (Join-Path $StageDir "app")
        Copy-Item -Force (Join-Path $RepoRoot "requirements.txt") $StageDir
        $ZipPath = Join-Path $DistDir "WarehouseSim-win64.zip"
        if (Test-Path $ZipPath) { Remove-Item -Force $ZipPath }
        Compress-Archive -Path "$StageDir\*" -DestinationPath $ZipPath
        Write-Host "[package.ps1] Created $ZipPath"
    }
} else {
    Write-Host "[package.ps1] Building Linux C engines..."
    & bash (Join-Path $PSScriptRoot "build.sh")
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    & bash (Join-Path $PSScriptRoot "package.sh")
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
