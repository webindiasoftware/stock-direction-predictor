param(
    [switch]$AutoStart
)

$ErrorActionPreference = "Stop"

$ProjectDir = Split-Path -Parent $PSScriptRoot
$PythonW = Join-Path $ProjectDir ".venv\Scripts\pythonw.exe"
if (-not (Test-Path $PythonW)) {
    $PythonW = Join-Path $ProjectDir ".venv\Scripts\python.exe"
}
$LauncherPy = Join-Path $ProjectDir "scripts\launcher.py"

$WshShell = New-Object -ComObject WScript.Shell

function New-AppShortcut {
    param(
        [string]$ShortcutPath,
        [string]$Arguments,
        [string]$Description
    )
    $ParentDir = Split-Path -Parent $ShortcutPath
    if (-not (Test-Path $ParentDir)) {
        New-Item -ItemType Directory -Path $ParentDir -Force | Out-Null
    }
    $Shortcut = $WshShell.CreateShortcut($ShortcutPath)
    $Shortcut.TargetPath = $PythonW
    $Shortcut.Arguments = $Arguments
    $Shortcut.WorkingDirectory = $ProjectDir
    $Shortcut.Description = $Description
    $Shortcut.IconLocation = "$env:SystemRoot\System32\shell32.dll,21"
    $Shortcut.Save()
    Write-Output "Created: $ShortcutPath"
}

$DesktopDir = [Environment]::GetFolderPath("Desktop")
if ([string]::IsNullOrWhiteSpace($DesktopDir)) { $DesktopDir = Join-Path $env:USERPROFILE "Desktop" }
$ProgramsDir = [Environment]::GetFolderPath("Programs")
if ([string]::IsNullOrWhiteSpace($ProgramsDir)) { $ProgramsDir = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs" }
$StartupDir = [Environment]::GetFolderPath("Startup")
if ([string]::IsNullOrWhiteSpace($StartupDir)) { $StartupDir = Join-Path $ProgramsDir "Startup" }

$DesktopLink = Join-Path $DesktopDir "Share Market Predictor.lnk"
$StartMenuLink = Join-Path $ProgramsDir "Share Market Predictor.lnk"

New-AppShortcut -ShortcutPath $DesktopLink -Arguments "`"$LauncherPy`"" -Description "Open Share Market UP/DOWN Direction Predictor"
New-AppShortcut -ShortcutPath $StartMenuLink -Arguments "`"$LauncherPy`"" -Description "Open Share Market UP/DOWN Direction Predictor"

if ($AutoStart) {
    $StartupLink = Join-Path $StartupDir "Share Market Predictor (Background).lnk"
    New-AppShortcut -ShortcutPath $StartupLink -Arguments "`"$LauncherPy`" --background" -Description "Start Share Market Predictor server automatically on Windows login"
}
