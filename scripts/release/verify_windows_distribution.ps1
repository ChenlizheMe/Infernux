param(
    [Parameter(Mandatory)][string]$ReleaseDirectory,
    [Parameter(Mandatory)][string]$HubVersion,
    [Parameter(Mandatory)][string]$ProductVersion,
    [Parameter(Mandatory)][string]$PlatformDirectory,
    [Parameter(Mandatory)][string]$PlayerVersion,
    [string]$Thumbprint = '',
    [switch]$Signed
)
$ErrorActionPreference = 'Stop'
$root = (Get-Item -LiteralPath $ReleaseDirectory).FullName
$installer = Join-Path $root "InfernuxHubInstaller-$HubVersion-windows-x64.exe"
$archivePath = Join-Path $root "InfernuxHub-$HubVersion-windows-x64-full.zip"
$temporary = Join-Path ([IO.Path]::GetTempPath()) ("infernux-signature-check-" + [guid]::NewGuid().ToString('N') + '.exe')
$player = Join-Path ([IO.Path]::GetTempPath()) ("infernux-player-check-" + [guid]::NewGuid().ToString('N') + '.dll')
try {
    python "$PSScriptRoot/verify_player_host.py" $PlatformDirectory --extract $player
    if ($LASTEXITCODE -ne 0) { throw 'Cannot verify the packaged Windows Player runtime DLL.' }
    $archive = [IO.Compression.ZipFile]::OpenRead($archivePath)
    try {
        $entries = @($archive.Entries | Where-Object { $_.FullName -eq 'Infernux Hub.exe' })
        if ($entries.Count -ne 1) { throw 'Expected exactly one Hub executable in the update archive.' }
        [IO.Compression.ZipFileExtensions]::ExtractToFile($entries[0], $temporary)
    } finally { $archive.Dispose() }
    foreach ($file in @($installer, $temporary, $player)) {
        if ($Signed) {
            $version = if ($file -eq $player) { $PlayerVersion } else { $ProductVersion }
            & "$PSScriptRoot/verify_windows_signature.ps1" -Path $file -Thumbprint $Thumbprint -ProductVersion $version
        } elseif ((Get-AuthenticodeSignature -LiteralPath $file).Status -ne 'NotSigned') {
            throw 'Unsigned publication cannot contain test-signed or unexpectedly signed executables.'
        }
    }
} finally {
    if (Test-Path -LiteralPath $temporary) { Remove-Item -LiteralPath $temporary }
    if (Test-Path -LiteralPath $player) { Remove-Item -LiteralPath $player }
}
