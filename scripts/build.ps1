<#
.SYNOPSIS
    Build the Parallel Warehouse C engines on Windows using CMake.
.DESCRIPTION
    Configures and builds engine_serial, engine_omp, engine_mpi (if MS-MPI is installed),
    and bench_kernels into engine/build/.
#>
[CmdletBinding()]
param(
    [ValidateSet("Release", "Debug", "RelWithDebInfo", "MinSizeRel")]
    [string]$Configuration = "Release",

    [string]$Generator = ""
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$EngineDir = Join-Path $RepoRoot "engine"
$BuildDir = Join-Path $EngineDir "build"

$cmakeArgs = @("-S", $EngineDir, "-B", $BuildDir)
if ($Generator -ne "") {
    $cmakeArgs += @("-G", $Generator)
}

# For single-config generators (e.g. MinGW Makefiles, Ninja), pass CMAKE_BUILD_TYPE
if ($Generator -match "Ninja|Makefiles") {
    $cmakeArgs += "-DCMAKE_BUILD_TYPE=$Configuration"
}

Write-Host "[build.ps1] Configuring CMake..."
& cmake @cmakeArgs
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Write-Host "[build.ps1] Building ($Configuration)..."
& cmake --build $BuildDir --config $Configuration --parallel
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Write-Host "[build.ps1] Built binaries:"
$searchDirs = @(
    (Join-Path $BuildDir $Configuration),
    $BuildDir
)
foreach ($bin in @("engine_serial.exe", "engine_omp.exe", "engine_mpi.exe", "bench_kernels.exe")) {
    foreach ($dir in $searchDirs) {
        $candidate = Join-Path $dir $bin
        if (Test-Path $candidate) {
            Write-Host "  - $candidate"
            break
        }
    }
}
