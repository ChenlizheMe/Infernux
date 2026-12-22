param(
    [Parameter(Mandatory)]
    [ValidateSet('1.4.328.1')]
    [string]$Version,
    [switch]$Runtime
)

$ErrorActionPreference = 'Stop'
# Installer names and SHA-256 values from LunarG's Windows files.json catalog.
if ($Runtime) {
    $filename = "VulkanRT-X64-$Version-Installer.exe"
    $digest = 'ded3ae89bb4ba93db6230aa956251c5cd538c11fad5492c015dea27e3a369684'
    $arguments = @('/S')
} else {
    $filename = "vulkansdk-windows-X64-$Version.exe"
    $digest = 'a8675df6d538079c2a719a9373994948091db785b48f142e024254e76348d16c'
    $arguments = @('--accept-licenses', '--default-answer', '--confirm-command', 'install')
}

$installer = Join-Path $env:RUNNER_TEMP $filename
Invoke-WebRequest -Uri "https://sdk.lunarg.com/sdk/download/$Version/windows/$filename" -OutFile $installer
if ((Get-FileHash -LiteralPath $installer -Algorithm SHA256).Hash -ne $digest) {
    throw "Unexpected checksum for $filename"
}
$process = Start-Process -Wait -WindowStyle Hidden -PassThru -WorkingDirectory $env:RUNNER_TEMP `
    -FilePath $installer -ArgumentList $arguments
if ($process.ExitCode -ne 0) {
    throw "$filename exited with code $($process.ExitCode)"
}
