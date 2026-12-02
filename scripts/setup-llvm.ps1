<#
.SYNOPSIS
    Optional setup for building the archsem-llvm backend on Windows.

.DESCRIPTION
    archsem-llvm is not part of the default workspace build; it needs a local
    LLVM install whose major version matches the llvm-sys dependency in
    archsem-llvm/Cargo.toml. This script finds and checks such an install and
    sets the environment llvm-sys needs. It never writes into the repository or
    the LLVM install.

    1. Picks the install from -Prefix, then $env:LLVM_SYS_<ver>_PREFIX, then
       llvm-config on PATH, then the official installer location.
    2. Checks the llvm-config version and that the path has no spaces (llvm-sys
       word-splits `llvm-config --cflags`). -MirrorTo makes a space-free copy
       of the parts llvm-sys reads.
    3. Checks the non-Windows libraries in `llvm-config --system-libs`. Some
       LLVM Windows distributions list libxml2s.lib without shipping it; LLVM
       only uses libxml2 for manifest merging (llvm-mt), which the C API that
       archsem-llvm calls never reaches. For that library alone, the script
       builds an empty stub archive in a per-user cache directory and puts the
       directory on LIB. Any other missing library is reported, not stubbed.
    4. Sets LLVM_SYS_<ver>_PREFIX (and LIB when a stub is needed) for the
       current PowerShell session, and with -Persist for the user.

.PARAMETER Prefix
    LLVM install root (the directory containing bin\llvm-config.exe).

.PARAMETER MirrorTo
    Copy include\, lib\ and bin\llvm-config.exe from the install to this
    space-free directory and use the copy.

.PARAMETER ShimDir
    Where stub libraries are written. Defaults to
    %LOCALAPPDATA%\archsem\llvm-shims\llvm-<major>.

.PARAMETER Persist
    Also store the variables in the user environment, for new shells.

.EXAMPLE
    .\scripts\setup-llvm.ps1
    Configure the current PowerShell session.

.EXAMPLE
    .\scripts\setup-llvm.ps1 -Prefix 'C:\Program Files\LLVM' -MirrorTo C:\LLVM21 -Persist
#>
[CmdletBinding()]
param(
    [string]$Prefix,
    [string]$MirrorTo,
    [string]$ShimDir,
    [switch]$Persist
)

# Environment variables are process-wide, so a plain run configures the
# calling session. The script block keeps helpers out of a dot-sourced caller.
& {
    $ErrorActionPreference = 'Stop'

    function Write-Step([string]$Message) { Write-Host "==> $Message" -ForegroundColor Cyan }
    function Stop-Setup([string]$Message) { throw "setup-llvm: $Message" }

    # ── The LLVM version llvm-sys expects ──
    $repo = Split-Path -Parent $PSScriptRoot
    $manifest = Join-Path $repo 'architectura\Cargo.toml'
    $match = Select-String -Path $manifest -Pattern 'llvm-sys\s*=\s*\{[^}]*version\s*=\s*"(\d+)"' |
        Select-Object -First 1
    if (-not $match) { Stop-Setup "cannot find the llvm-sys version in $manifest" }
    $sysVersion = $match.Matches[0].Groups[1].Value       # e.g. 211 = LLVM 21.1
    $major = [string][math]::Floor([int]$sysVersion / 10)
    $prefixVar = "LLVM_SYS_${sysVersion}_PREFIX"
    Write-Step "architectura (llvm feature) uses llvm-sys $sysVersion (LLVM $major); prefix variable $prefixVar"

    # ── Find the install ──
    # An explicit -Prefix is the only candidate; otherwise search.
    $candidates = @()
    if ($Prefix) {
        if (-not (Test-Path (Join-Path $Prefix 'bin\llvm-config.exe'))) {
            Stop-Setup "-Prefix $Prefix has no bin\llvm-config.exe"
        }
        $candidates += $Prefix
    } else {
        $fromEnv = [Environment]::GetEnvironmentVariable($prefixVar)
        if ($fromEnv) { $candidates += $fromEnv }
        $onPath = Get-Command llvm-config -ErrorAction SilentlyContinue
        if ($onPath) { $candidates += (Split-Path -Parent (Split-Path -Parent $onPath.Source)) }
        if ($env:ProgramFiles) { $candidates += (Join-Path $env:ProgramFiles 'LLVM') }
    }

    $root = $null
    foreach ($candidate in $candidates) {
        $config = Join-Path $candidate 'bin\llvm-config.exe'
        if (-not (Test-Path $config)) { continue }
        $version = (& $config --version).Trim()
        if ($version.Split('.')[0] -eq $major) { $root = $candidate; break }
        Write-Warning "skipping $candidate (LLVM $version, need $major.x)"
        if ($Prefix -and $candidate -eq $Prefix) { Stop-Setup "-Prefix $Prefix is LLVM $version, not $major.x" }
    }
    if (-not $root) {
        Stop-Setup ("no LLVM $major install with bin\llvm-config.exe found. Install LLVM $major " +
            "(a build that includes llvm-config and the static libraries) and pass -Prefix.")
    }
    $root = (Resolve-Path $root).Path
    Write-Step "found LLVM $((& (Join-Path $root 'bin\llvm-config.exe') --version).Trim()) at $root"

    # ── llvm-sys cannot handle spaces in the include path ──
    if ($MirrorTo) {
        if ($MirrorTo -match '\s') { Stop-Setup "-MirrorTo must not contain spaces: $MirrorTo" }
        Write-Step "mirroring include\, lib\ and bin\llvm-config.exe to $MirrorTo"
        foreach ($dir in 'include', 'lib') {
            & robocopy (Join-Path $root $dir) (Join-Path $MirrorTo $dir) /E /NFL /NDL /NJH /NJS /NP | Out-Null
            if ($LASTEXITCODE -ge 8) { Stop-Setup "robocopy of $dir failed ($LASTEXITCODE)" }
        }
        New-Item -ItemType Directory -Force (Join-Path $MirrorTo 'bin') | Out-Null
        foreach ($tool in 'llvm-config.exe', 'llvm-lib.exe') {
            $source = Join-Path $root "bin\$tool"
            if (Test-Path $source) { Copy-Item $source (Join-Path $MirrorTo "bin\$tool") -Force }
        }
        $root = (Resolve-Path $MirrorTo).Path
    } elseif ($root -match '\s') {
        Stop-Setup ("$root contains a space; llvm-sys word-splits llvm-config --cflags and cannot " +
            "use it. Re-run with -MirrorTo <space-free directory> to use a copy.")
    }
    $config = Join-Path $root 'bin\llvm-config.exe'
    $libDir = (& $config --libdir).Trim()

    # ── Third-party system libraries the install must provide ──
    # Windows SDK libraries are found by the MSVC toolchain itself.
    $windowsSdk = @('advapi32', 'kernel32', 'ntdll', 'ole32', 'oleaut32', 'psapi', 'shell32',
        'user32', 'uuid', 'version', 'ws2_32', 'dbghelp', 'bcrypt', 'ucrt', 'msvcrt')
    $stubbable = @('libxml2s', 'libxml2')
    $searchDirs = @($libDir) + (($env:LIB -split ';') | Where-Object { $_ })
    $missing = @()
    foreach ($entry in ((& $config --system-libs --link-static).Trim() -split '\s+' | Where-Object { $_ })) {
        # MSVC builds list `name.lib`; other toolchains use `-lname`.
        if ($entry.StartsWith('-l')) { $entry = $entry.Substring(2) }
        $name = [IO.Path]::GetFileNameWithoutExtension($entry)
        if ($windowsSdk -contains $name.ToLowerInvariant()) { continue }
        $found = $searchDirs | Where-Object { Test-Path (Join-Path $_ "$name.lib") } | Select-Object -First 1
        if (-not $found) { $missing += $name }
    }
    $unstubbable = $missing | Where-Object { $stubbable -notcontains $_ }
    if ($unstubbable) {
        Stop-Setup ("llvm-config lists system libraries this install does not ship: " +
            ($unstubbable -join ', ') + ". Install them and add their directory to LIB.")
    }

    # ── Stub the libxml2 library LLVM lists but does not ship ──
    $shimNeeded = [bool]$missing
    if ($shimNeeded) {
        if (-not $ShimDir) {
            $ShimDir = Join-Path $env:LOCALAPPDATA "archsem\llvm-shims\llvm-$major"
        }
        New-Item -ItemType Directory -Force $ShimDir | Out-Null
        $archiver = Join-Path $root 'bin\llvm-lib.exe'
        if (-not (Test-Path $archiver)) {
            $archiver = (Get-Command llvm-lib, lib -ErrorAction SilentlyContinue | Select-Object -First 1).Source
        }
        if (-not $archiver) { Stop-Setup 'need llvm-lib.exe (LLVM bin) or lib.exe (MSVC) to build the stub' }

        $work = Join-Path ([IO.Path]::GetTempPath()) ("archsem-llvm-shim-" + [guid]::NewGuid())
        New-Item -ItemType Directory $work | Out-Null
        try {
            # An archive with no members is rejected by link.exe, so the stub
            # carries one empty object file. Nothing references it, so the
            # linker never pulls it into a binary.
            $source = Join-Path $work 'shim.rs'
            $object = Join-Path $work 'shim.obj'
            Set-Content -Path $source -Value '#![no_std]' -Encoding ASCII
            & rustc --crate-type=lib --emit=obj -C panic=abort --target x86_64-pc-windows-msvc -o $object $source
            if ($LASTEXITCODE -ne 0) { Stop-Setup 'rustc could not build the stub object' }
            foreach ($name in $missing) {
                $lib = Join-Path $ShimDir "$name.lib"
                & $archiver "/out:$lib" $object | Out-Null
                if ($LASTEXITCODE -ne 0) { Stop-Setup "could not create $lib" }
                Write-Step "stubbed $name.lib (unused by the LLVM C API) in $ShimDir"
            }
        } finally {
            Remove-Item -Recurse -Force $work -ErrorAction SilentlyContinue
        }
    }

    # ── Environment ──
    function Add-PathEntry([string]$List, [string]$Entry) {
        $entries = @(($List -split ';') | Where-Object { $_ })
        if ($entries -contains $Entry) { return ($entries -join ';') }
        return ((@($Entry) + $entries) -join ';')
    }
    Set-Item "env:$prefixVar" $root
    if ($shimNeeded) { $env:LIB = Add-PathEntry $env:LIB $ShimDir }

    if ($Persist) {
        [Environment]::SetEnvironmentVariable($prefixVar, $root, 'User')
        if ($shimNeeded) {
            $userLib = [Environment]::GetEnvironmentVariable('LIB', 'User')
            [Environment]::SetEnvironmentVariable('LIB', (Add-PathEntry $userLib $ShimDir), 'User')
        }
        Write-Step 'stored in the user environment; new shells pick it up'
        Write-Host '    A Visual Studio Developer prompt replaces LIB; run this script there again if needed.'
    }

    Write-Host ''
    Write-Host "  $prefixVar = $root"
    if ($shimNeeded) { Write-Host "  LIB          += $ShimDir" }
    Write-Host ''
    Write-Host 'Ready in this session:  cargo +1.88.0 test --locked -p architectura --features llvm,x86,arm64 --test llvm_shared_conformance'
}
