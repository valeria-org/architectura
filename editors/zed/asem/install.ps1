# Build the Asem language server and Zed extension, then install the extension.
#
# Zed builds a *dev* extension itself, but a dev extension has to be registered
# through the command palette. This script produces the same artifacts and drops
# them straight into Zed's installed-extensions directory, so an install is one
# command and a rebuild is the same command again.

[CmdletBinding()]
param(
    # Where Zed keeps its extensions. Override for a non-default --user-data-dir.
    [string] $ExtensionsDir = (Join-Path $env:LOCALAPPDATA 'Zed\extensions\installed')
)

$ErrorActionPreference = 'Stop'

$extensionDir = $PSScriptRoot
$repoRoot = (Resolve-Path (Join-Path $extensionDir '..\..\..')).Path
$destination = Join-Path $ExtensionsDir 'asem'

Write-Host "Building the language server..." -ForegroundColor Cyan
& cargo build --release --manifest-path (Join-Path $repoRoot 'Cargo.toml') -p archsem-lsp
if ($LASTEXITCODE -ne 0) { throw "cargo build -p archsem-lsp failed" }

Write-Host "Building the Zed extension..." -ForegroundColor Cyan
Push-Location $extensionDir
try {
    & cargo build --release --target wasm32-wasip2
    if ($LASTEXITCODE -ne 0) {
        throw "extension build failed; `rustup target add wasm32-wasip2` may be missing"
    }
}
finally {
    Pop-Location
}

$component = Join-Path $extensionDir 'target\wasm32-wasip2\release\zed_asem.wasm'
if (-not (Test-Path $component)) { throw "the built component is missing: $component" }

Write-Host "Installing into $destination" -ForegroundColor Cyan
if (Test-Path $destination) { Remove-Item -Recurse -Force $destination }
New-Item -ItemType Directory -Force -Path (Join-Path $destination 'languages\asem') | Out-Null
Copy-Item (Join-Path $extensionDir 'extension.toml') (Join-Path $destination 'extension.toml')
Copy-Item (Join-Path $extensionDir 'languages\asem\config.toml') `
          (Join-Path $destination 'languages\asem\config.toml')
Copy-Item (Join-Path $extensionDir 'languages\asem\semantic_token_rules.json') `
          (Join-Path $destination 'languages\asem\semantic_token_rules.json')
Copy-Item $component (Join-Path $destination 'extension.wasm')

$server = Join-Path $repoRoot 'target\release\archsem-lsp.exe'
if (-not (Test-Path $server)) { $server = Join-Path $repoRoot 'target/release/archsem-lsp' }

Write-Host ""
Write-Host "Installed. Restart Zed, or run 'zed: reload extensions'." -ForegroundColor Green
Write-Host "Language server: $server"
Write-Host ""
Write-Host "If you edit .asem files outside this checkout, point Zed at it:" -ForegroundColor Yellow
Write-Host '  "lsp": { "archsem-lsp": { "binary": { "path": "<path to archsem-lsp>" } } }'
Write-Host ""
Write-Host "Highlighting needs semantic tokens turned on for Asem:" -ForegroundColor Yellow
Write-Host '  "languages": { "Asem": { "semantic_tokens": "full" } }'
