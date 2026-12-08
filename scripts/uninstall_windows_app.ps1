$ErrorActionPreference = "SilentlyContinue"

$DesktopDir = [Environment]::GetFolderPath("Desktop")
if ([string]::IsNullOrWhiteSpace($DesktopDir)) { $DesktopDir = Join-Path $env:USERPROFILE "Desktop" }
$ProgramsDir = [Environment]::GetFolderPath("Programs")
if ([string]::IsNullOrWhiteSpace($ProgramsDir)) { $ProgramsDir = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs" }
$StartupDir = [Environment]::GetFolderPath("Startup")
if ([string]::IsNullOrWhiteSpace($StartupDir)) { $StartupDir = Join-Path $ProgramsDir "Startup" }

$Links = @(
    (Join-Path $DesktopDir "Share Market Predictor.lnk"),
    (Join-Path $ProgramsDir "Share Market Predictor.lnk"),
    (Join-Path $StartupDir "Share Market Predictor (Background).lnk")
)

foreach ($Link in $Links) {
    if (Test-Path $Link) {
        Remove-Item $Link -Force
        Write-Output "Removed: $Link"
    }
}
