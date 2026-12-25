param(
    [string]$Arch = "sm_86",
    [switch]$MultiArch,
    [string]$CudaPath = "",
    [string]$VcvarsPath = ""
)

$ErrorActionPreference = 'Stop'

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$BuildDir = Join-Path $Root 'build'
New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null

# Locate CUDA toolkit (explicit -CudaPath -> local .venv nvidia-cuda-nvcc -> CUDA_PATH env -> nvcc on PATH)
if (-not $CudaPath) {
    $venvCuda = Join-Path $Root '.venv\Lib\site-packages\nvidia\cu13'
    if (Test-Path "$venvCuda\bin\nvcc.exe") {
        $CudaPath = $venvCuda
    } elseif ($env:CUDA_PATH -and (Test-Path "$env:CUDA_PATH\bin\nvcc.exe")) {
        $CudaPath = $env:CUDA_PATH
    } else {
        $nvccCmd = Get-Command nvcc -ErrorAction SilentlyContinue
        if ($nvccCmd) { $CudaPath = Split-Path -Parent (Split-Path -Parent $nvccCmd.Source) }
    }
}
if (-not $CudaPath -or -not (Test-Path "$CudaPath\bin\nvcc.exe")) {
    throw "nvcc.exe not found. Pass -CudaPath, install CUDA Toolkit, or install nvidia-cuda-nvcc in .venv."
}

# Locate MSVC vcvars64.bat (explicit -VcvarsPath -> vswhere -> common install paths)
if (-not $VcvarsPath) {
    $vswhere = 'C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe'
    if (Test-Path $vswhere) {
        $vsPaths = & $vswhere -all -products * -property installationPath 2>$null
        foreach ($p in $vsPaths) {
            if ($p) {
                $cand = Join-Path $p 'VC\Auxiliary\Build\vcvars64.bat'
                if (Test-Path $cand) { $VcvarsPath = $cand; break }
            }
        }
    }
    if (-not $VcvarsPath) {
        $searchRoots = @(
            'C:\Program Files\Microsoft Visual Studio',
            'C:\Program Files (x86)\Microsoft Visual Studio',
            'N:\Applications\Microsoft Visual Studio'
        )
        if ($env:VSINSTALLDIR) { $searchRoots = @($env:VSINSTALLDIR) + $searchRoots }
        foreach ($sr in $searchRoots) {
            foreach ($pat in @("$sr\VC\Auxiliary\Build\vcvars64.bat", "$sr\*\*\VC\Auxiliary\Build\vcvars64.bat")) {
                $found = Get-Item $pat -ErrorAction SilentlyContinue | Select-Object -First 1
                if ($found) { $VcvarsPath = $found.FullName; break }
            }
            if ($VcvarsPath) { break }
        }
    }
}
if (-not $VcvarsPath -or -not (Test-Path $VcvarsPath)) {
    throw "Visual Studio C++ Build Tools (vcvars64.bat) not found. Install VS Build Tools or pass -VcvarsPath."
}

if ($MultiArch) {
    # Portable fatbin covering Ampere (RTX 30xx, A100), Ada (RTX 40xx), Hopper (H100), Blackwell (RTX 50xx, B200) + PTX JIT fallback
    $archFlags = "-gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90 -gencode arch=compute_100,code=sm_100 -gencode arch=compute_120,code=sm_120 -gencode arch=compute_86,code=compute_86"
} else {
    $archFlags = "-arch=$Arch"
}

$cuSrc  = Join-Path $Root 'src\daughter_engine.cu'
$cliSrc = Join-Path $Root 'src\bench_cli.cpp'
$dllOut = Join-Path $BuildDir 'daughter_engine.dll'
$libOut = Join-Path $BuildDir 'daughter_engine.lib'
$exeOut = Join-Path $BuildDir 'daughter.exe'

# Bundle cudart DLL next to build outputs if present
$cudartDll = Get-ChildItem "$CudaPath\bin" -Recurse -Filter "cudart64_*.dll" -ErrorAction SilentlyContinue | Select-Object -First 1
if ($cudartDll) {
    Copy-Item -Force $cudartDll.FullName (Join-Path $BuildDir $cudartDll.Name)
}

$batFile = Join-Path $BuildDir 'do_build.bat'
@"
@echo off
call "$VcvarsPath" >nul
if errorlevel 1 exit /b 1
set "PATH=$CudaPath\bin;$CudaPath\bin\x86_64;%PATH%"
nvcc -O3 $archFlags -std=c++17 -allow-unsupported-compiler --use_fast_math --ptxas-options=-v -I"$CudaPath\include" -I"$Root\src" -L"$CudaPath\lib\x64" --shared "$cuSrc" -o "$dllOut" -lcudart
if errorlevel 1 exit /b 1
cl /nologo /O2 /EHsc /std:c++17 /I"$Root\src" "$cliSrc" "$libOut" shell32.lib ws2_32.lib /Fe:"$exeOut" /Fo:"$BuildDir\bench_cli.obj"
if errorlevel 1 exit /b 1
"@ | Set-Content -Encoding ASCII $batFile

cmd /c "`"$batFile`""
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "Build succeeded: $dllOut, $exeOut"
