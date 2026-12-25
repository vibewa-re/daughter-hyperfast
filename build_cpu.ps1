param(
    [string]$VcvarsPath = ""
)

$ErrorActionPreference = 'Stop'

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$BuildDir = Join-Path $Root 'build'
New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null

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

$cpuSrc = Join-Path $Root 'src\daughter_cpu.cpp'
$asmSrc = Join-Path $Root 'src\avx2_gemm_win64.asm'
$cliSrc = Join-Path $Root 'src\cpu_cli.cpp'
$asmObj = Join-Path $BuildDir 'avx2_gemm_win64.obj'
$dllOut = Join-Path $BuildDir 'daughter_cpu.dll'
$libOut = Join-Path $BuildDir 'daughter_cpu.lib'
$exeOut = Join-Path $BuildDir 'daughter_cpu.exe'

$batFile = Join-Path $BuildDir 'do_build_cpu.bat'
@"
@echo off
call "$VcvarsPath" >nul
if errorlevel 1 exit /b 1
ml64 /nologo /c /Fo"$asmObj" "$asmSrc"
if errorlevel 1 exit /b 1
cl /nologo /O2 /Oi /Ot /arch:AVX2 /EHsc /std:c++17 /W3 /LD /DDAUGHTER_HAS_ASM_GEMM=1 /I"$Root\src" "$cpuSrc" "$asmObj" /Fe:"$dllOut" /Fo:"$BuildDir\daughter_cpu.obj" /link /IMPLIB:"$libOut"
if errorlevel 1 exit /b 1
cl /nologo /O2 /arch:AVX2 /EHsc /std:c++17 /W3 /I"$Root\src" "$cliSrc" "$libOut" shell32.lib ws2_32.lib /Fe:"$exeOut" /Fo:"$BuildDir\cpu_cli.obj"
if errorlevel 1 exit /b 1
"@ | Set-Content -Encoding ASCII $batFile

cmd /c "`"$batFile`""
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "Build succeeded: $dllOut, $exeOut"
