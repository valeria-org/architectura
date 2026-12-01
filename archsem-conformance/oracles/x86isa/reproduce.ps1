[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
$Distro = "Ubuntu-24.04"
$ExpectedPackageVersion = "8.5dfsg-5build3"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Acl2Input = Join-Path $Root "mov_rax_rbx.lsp"
$ObservedResponse = Join-Path $Root "fixtures/mov_rax_rbx.response.json"

function Write-UnavailableResponse {
    param(
        [Parameter(Mandatory = $true)][string]$Reason,
        [Parameter(Mandatory = $true)][string]$Detail
    )

    $response = Get-Content -LiteralPath $ObservedResponse -Raw | ConvertFrom-Json
    $response.result = [PSCustomObject][ordered]@{
        status = "unavailable"
        reason = $Reason
        detail = $Detail
    }
    $response | ConvertTo-Json -Depth 32 -Compress
    exit 77
}

if (-not (Get-Command wsl.exe -ErrorAction SilentlyContinue)) {
    Write-UnavailableResponse "model_not_installed" "wsl.exe is not installed"
}

$distros = (& wsl.exe --list --quiet 2>$null | Out-String) -replace "`0", ""
if ($distros -notmatch "(?m)^$([regex]::Escape($Distro))\s*$") {
    Write-UnavailableResponse "model_not_installed" "WSL distribution Ubuntu-24.04 is not installed"
}

$packageOutput = & wsl.exe -d $Distro -- dpkg-query -W acl2 acl2-books 2>&1 | Out-String
if ($LASTEXITCODE -ne 0) {
    Write-UnavailableResponse "model_not_installed" "acl2 and acl2-books are not installed in Ubuntu-24.04"
}
foreach ($package in @("acl2", "acl2-books")) {
    if ($packageOutput -notmatch "(?m)^$package\s+$([regex]::Escape($ExpectedPackageVersion))\s*$") {
        Write-UnavailableResponse "toolchain_incompatible" "$package is not exactly $ExpectedPackageVersion"
    }
}

$sources = [ordered]@{
    "/usr/share/acl2-8.5dfsg/books/projects/x86isa/machine/instructions/move.lisp" = "fbc6c82120feedc72995ab214fb9a335feb6475ae89f7b16338fb207cb7bf24d"
    "/usr/share/acl2-8.5dfsg/books/projects/x86isa/machine/inst-listing.lisp" = "3d81a69e4767d79f32fb334473375ee695ca791628b5d97a422d734136f83dda"
    "/usr/share/acl2-8.5dfsg/books/projects/x86isa/machine/x86.lisp" = "5f9a7f4d72487ecebf5532d4f7eb63b904f73d1c4573d8ccd02d379163d040b3"
    "/usr/share/acl2-8.5dfsg/books/projects/x86isa/tools/execution/init-state.lisp" = "976ff9ffc164c064add9f54e5f289a27fdaeadfa9c66fde40832a4e773e7eddc"
}
$hashOutput = & wsl.exe -d $Distro -- sha256sum @($sources.Keys) 2>&1 | Out-String
if ($LASTEXITCODE -ne 0) {
    Write-UnavailableResponse "model_not_installed" "one or more pinned x86isa source files are absent"
}
foreach ($source in $sources.Keys) {
    $expected = "$($sources[$source])  $source"
    if (($hashOutput -split "`r?`n") -notcontains $expected) {
        Write-UnavailableResponse "toolchain_incompatible" "x86isa source hash differs for $source"
    }
}

$acl2Image = & wsl.exe -d $Distro -- sha256sum /usr/lib/acl2-8.5dfsg/saved_acl2 2>&1 | Out-String
if ($LASTEXITCODE -ne 0 -or $acl2Image.Trim() -ne "3115a9838f2f2fbbaa3c4a5a8675227956f8d05d00dc40d10f98ae557076a4e5  /usr/lib/acl2-8.5dfsg/saved_acl2") {
    Write-UnavailableResponse "toolchain_incompatible" "the ACL2 saved-image hash differs from the retained execution environment"
}

& wsl.exe -d $Distro -- bash -lc "test -x /usr/bin/gcc" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-UnavailableResponse "dependency_unavailable" "the packaged ACL2/GCL x86isa loader requires /usr/bin/gcc"
}

$acl2Output = Get-Content -LiteralPath $Acl2Input -Raw |
    & wsl.exe -d $Distro -- bash -lc "timeout 240 acl2" 2>&1 |
    Out-String
$acl2Exit = $LASTEXITCODE
if ($acl2Exit -eq 124) {
    Write-UnavailableResponse "timeout" "ACL2/x86isa did not finish within 240 seconds"
}
if ($acl2Exit -ne 0) {
    Write-UnavailableResponse "execution_failed" "ACL2/x86isa exited with status $acl2Exit"
}

$expectedResult = "ARCHSEM-X86ISA-RESULT\s+\(\(:RAX \. 8738\) \(:RBX \. 8738\) \(:RIP \. 4099\) \(:RFLAGS \. 2\) \(:MS\) \(:FAULT\)\)\s+:PASSED"
if ($acl2Output -notmatch $expectedResult) {
    [Console]::Error.WriteLine("ACL2/x86isa executed, but its architectural result differs from the retained witness")
    [Console]::Error.WriteLine($acl2Output)
    exit 1
}

# Emit the exact bound protocol response only after package, source, and model
# output checks have all succeeded.
Get-Content -LiteralPath $ObservedResponse -Raw
