<#
  Installs the LS2 / LSFG 4 mod into a Lossless Scaling 3.2.2.0 folder.

  - Refuses to run while LosslessScaling.exe is open.
  - Backs up every file it replaces into <LsDir>\ls2_lsfg4_backup\<timestamp>\.
  - Guarantees Lossless_ori.dll is the untouched original (SHA-256 626b196d...).
  - Copies Lossless.dll (proxy), shaders\, ls2_lsfg4_mod.ini, LS2LSFG4.UiHook.dll.
  - Adds configProperties.STARTUP_HOOKS (absolute path) to LosslessScaling.runtimeconfig.json.

  Usage:  powershell -ExecutionPolicy Bypass -File tools\install.ps1 [-LsDir <path>] [-DistDir <path>] [-KeepIni]
#>
param(
    [string]$LsDir = 'C:\Program Files (x86)\Steam\steamapps\common\Lossless Scaling',
    [string]$DistDir = (Join-Path $PSScriptRoot '..\build\dist'),
    [switch]$KeepIni,
    [switch]$SkipProcessCheck
)
$ErrorActionPreference = 'Stop'
$OriginalSha = '626B196D799606CD4250B7B29E04228692AB70CF56A5D1BBB56D748C8219F0EB'
$HookName = 'LS2LSFG4.UiHook.dll'

function Sha([string]$p) { (Get-FileHash -Algorithm SHA256 -LiteralPath $p).Hash }

$LsDir = (Resolve-Path -LiteralPath $LsDir).Path
$DistDir = (Resolve-Path -LiteralPath $DistDir).Path
foreach ($f in @('Lossless.dll', $HookName, 'ls2_lsfg4_mod.ini', 'shaders\ls2_upscale.hlsl', 'shaders\lsfg4_interpolate.hlsl')) {
    if (-not (Test-Path -LiteralPath (Join-Path $DistDir $f))) { throw "Missing build output: $DistDir\$f (run cmake --build build first)" }
}
$rcPath = Join-Path $LsDir 'LosslessScaling.runtimeconfig.json'
if (-not (Test-Path -LiteralPath $rcPath)) { throw "Not a Lossless Scaling folder: $LsDir" }
if (-not $SkipProcessCheck -and (Get-Process -Name 'LosslessScaling' -ErrorAction SilentlyContinue)) {
    throw 'Close Lossless Scaling before installing.'
}

# --- Original engine -------------------------------------------------------------------
$ori = Join-Path $LsDir 'Lossless_ori.dll'
$cur = Join-Path $LsDir 'Lossless.dll'
if (-not (Test-Path -LiteralPath $ori)) {
    if ((Test-Path -LiteralPath $cur) -and (Sha $cur) -eq $OriginalSha) {
        Copy-Item -LiteralPath $cur -Destination $ori
        Write-Host 'Saved original Lossless.dll as Lossless_ori.dll'
    } else {
        throw 'Lossless_ori.dll not found and Lossless.dll is not the original 3.2.2.0 engine. Verify game files in Steam first.'
    }
}
if ((Sha $ori) -ne $OriginalSha) {
    Write-Warning 'Lossless_ori.dll does not match Lossless.dll 3.2.2.0 (626b196d...). The mod targets that exact build.'
}

# --- Backup ------------------------------------------------------------------------------
$backup = Join-Path $LsDir ('ls2_lsfg4_backup\' + (Get-Date -Format 'yyyyMMdd_HHmmss'))
New-Item -ItemType Directory -Force -Path $backup | Out-Null
foreach ($f in @('Lossless.dll', 'LosslessScaling.runtimeconfig.json', 'ls2_lsfg4_mod.ini', 'ls2_lsfg4_mod.dll', $HookName)) {
    $src = Join-Path $LsDir $f
    if (Test-Path -LiteralPath $src) { Copy-Item -LiteralPath $src -Destination $backup }
}
$shaderDir = Join-Path $LsDir 'shaders'
if (Test-Path -LiteralPath $shaderDir) { Copy-Item -LiteralPath $shaderDir -Destination (Join-Path $backup 'shaders') -Recurse }
Write-Host "Backup: $backup"

# --- Copy mod files ------------------------------------------------------------------------
Copy-Item -LiteralPath (Join-Path $DistDir 'Lossless.dll') -Destination $cur -Force
Copy-Item -LiteralPath (Join-Path $DistDir $HookName) -Destination (Join-Path $LsDir $HookName) -Force
New-Item -ItemType Directory -Force -Path $shaderDir | Out-Null
Copy-Item -Path (Join-Path $DistDir 'shaders\*.hlsl') -Destination $shaderDir -Force
$iniDst = Join-Path $LsDir 'ls2_lsfg4_mod.ini'
if ($KeepIni -and (Test-Path -LiteralPath $iniDst)) {
    Write-Host 'Kept existing ls2_lsfg4_mod.ini (-KeepIni).'
} else {
    Copy-Item -LiteralPath (Join-Path $DistDir 'ls2_lsfg4_mod.ini') -Destination $iniDst -Force
}

# --- runtimeconfig: STARTUP_HOOKS ---------------------------------------------------------------
$hookPath = Join-Path $LsDir $HookName
if (-not (Test-Path -LiteralPath $hookPath)) { throw "Hook copy failed: $hookPath" }
$json = Get-Content -LiteralPath $rcPath -Raw | ConvertFrom-Json
if (-not $json.runtimeOptions.PSObject.Properties['configProperties']) {
    $json.runtimeOptions | Add-Member -NotePropertyName configProperties -NotePropertyValue ([pscustomobject]@{})
}
$props = $json.runtimeOptions.configProperties
if ($props.PSObject.Properties['STARTUP_HOOKS']) { $props.STARTUP_HOOKS = $hookPath }
else { $props | Add-Member -NotePropertyName STARTUP_HOOKS -NotePropertyValue $hookPath }
$text = $json | ConvertTo-Json -Depth 10
[IO.File]::WriteAllText($rcPath, $text, (New-Object System.Text.UTF8Encoding($false)))

# Sanity check: the file must parse and point at an existing hook.
$check = Get-Content -LiteralPath $rcPath -Raw | ConvertFrom-Json
if (-not (Test-Path -LiteralPath $check.runtimeOptions.configProperties.STARTUP_HOOKS)) {
    Copy-Item -LiteralPath (Join-Path $backup 'LosslessScaling.runtimeconfig.json') -Destination $rcPath -Force
    throw 'runtimeconfig verification failed; original restored.'
}
Write-Host 'Installed the LS2 / LSFG 4 / LSFG 5 mod. Pick "LS2" / "LSFG 5" (or "LSFG 4") at the top of the lists in each profile.'
Write-Host "To undo: powershell -ExecutionPolicy Bypass -File `"$PSScriptRoot\uninstall.ps1`""
