<#
  Removes the LS2 / LSFG 4 mod (V2) from a Lossless Scaling folder.

  Default: restores the newest backup made by install.ps1 (e.g. the previous V1 proxy).
  -RestoreOriginal: puts the untouched engine back (Lossless_ori.dll -> Lossless.dll).
  STARTUP_HOOKS is always removed from LosslessScaling.runtimeconfig.json FIRST, so the app
  can never be left pointing at a missing hook DLL (which would stop it from starting).

  Usage:  powershell -ExecutionPolicy Bypass -File tools\uninstall.ps1 [-LsDir <path>] [-RestoreOriginal]
#>
param(
    [string]$LsDir = 'C:\Program Files (x86)\Steam\steamapps\common\Lossless Scaling',
    [switch]$RestoreOriginal,
    [switch]$SkipProcessCheck
)
$ErrorActionPreference = 'Stop'
$HookName = 'LS2LSFG4.UiHook.dll'
$LsDir = (Resolve-Path -LiteralPath $LsDir).Path
if (-not $SkipProcessCheck -and (Get-Process -Name 'LosslessScaling' -ErrorAction SilentlyContinue)) {
    throw 'Close Lossless Scaling before uninstalling.'
}

# 1. Drop STARTUP_HOOKS.
$rcPath = Join-Path $LsDir 'LosslessScaling.runtimeconfig.json'
$json = Get-Content -LiteralPath $rcPath -Raw | ConvertFrom-Json
$props = $json.runtimeOptions.configProperties
if ($props -and $props.PSObject.Properties['STARTUP_HOOKS']) {
    $props.PSObject.Properties.Remove('STARTUP_HOOKS')
    [IO.File]::WriteAllText($rcPath, ($json | ConvertTo-Json -Depth 10), (New-Object System.Text.UTF8Encoding($false)))
    Write-Host 'Removed STARTUP_HOOKS from LosslessScaling.runtimeconfig.json'
}

# 2. Restore the engine DLL.
$cur = Join-Path $LsDir 'Lossless.dll'
$ori = Join-Path $LsDir 'Lossless_ori.dll'
if ($RestoreOriginal) {
    if (-not (Test-Path -LiteralPath $ori)) { throw 'Lossless_ori.dll not found; use Steam "Verify integrity of game files".' }
    Copy-Item -LiteralPath $ori -Destination $cur -Force
    Write-Host 'Restored the original Lossless.dll.'
} else {
    $root = Join-Path $LsDir 'ls2_lsfg4_backup'
    $latest = Get-ChildItem -LiteralPath $root -Directory -ErrorAction SilentlyContinue | Sort-Object Name -Descending | Select-Object -First 1
    if (-not $latest) { throw 'No backup found; rerun with -RestoreOriginal.' }
    foreach ($f in @('Lossless.dll', 'ls2_lsfg4_mod.ini')) {
        $src = Join-Path $latest.FullName $f
        if (Test-Path -LiteralPath $src) { Copy-Item -LiteralPath $src -Destination (Join-Path $LsDir $f) -Force }
    }
    $bsh = Join-Path $latest.FullName 'shaders'
    if (Test-Path -LiteralPath $bsh) { Copy-Item -Path (Join-Path $bsh '*') -Destination (Join-Path $LsDir 'shaders') -Force }
    Write-Host "Restored files from $($latest.FullName)"
}

# 3. Remove the hook DLL (safe now that STARTUP_HOOKS is gone).
$hook = Join-Path $LsDir $HookName
if (Test-Path -LiteralPath $hook) { Remove-Item -LiteralPath $hook -Force }
Write-Host 'Uninstall complete. Per-profile LS2/LSFG4 choices remain in %LOCALAPPDATA%\LS2LSFG4\profiles.txt.'
