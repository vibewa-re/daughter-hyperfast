$ErrorActionPreference = 'Stop'

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$BuildDir = Join-Path $Root 'build'
New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null

$Cuda = Join-Path $Root '.venv\Lib\site-packages\nvidia\cu13'
$Vcvars = 'N:\Applications\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat'

if (-not (Test-Path "$Cuda\bin\nvcc.exe")) {
    throw "nvcc.exe not found at $Cuda\bin\nvcc.exe"
}

$cuSrc  = Join-Path $Root 'src\daughter_engine.cu'
$cliSrc = Join-Path $Root 'src\bench_cli.cpp'
$dllOut = Join-Path $BuildDir 'daughter_engine.dll'
$libOut = Join-Path $BuildDir 'daughter_engine.lib'
$exeOut = Join-Path $BuildDir 'daughter_bench.exe'

# Copy cudart64_13.dll next to outputs so binaries run standalone without extra PATH edits
Copy-Item -Force "$Cuda\bin\x86_64\cudart64_13.dll" (Join-Path $BuildDir 'cudart64_13.dll')

$batFile = Join-Path $BuildDir 'do_build.bat'
@"
@echo off
call "$Vcvars" >nul
if errorlevel 1 exit /b 1
set "PATH=$Cuda\bin;$Cuda\bin\x86_64;%PATH%"
nvcc -O3 -arch=sm_86 -std=c++17 -allow-unsupported-compiler --use_fast_math --ptxas-options=-v -I"$Cuda\include" -I"$Root\src" -L"$Cuda\lib\x64" --shared "$cuSrc" -o "$dllOut" -lcudart
if errorlevel 1 exit /b 1
cl /nologo /O2 /EHsc /std:c++17 /I"$Root\src" "$cliSrc" "$libOut" /Fe:"$exeOut" /Fo:"$BuildDir\bench_cli.obj"
if errorlevel 1 exit /b 1
"@ | Set-Content -Encoding ASCII $batFile

cmd /c "`"$batFile`""
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "Build succeeded: $dllOut, $exeOut"
