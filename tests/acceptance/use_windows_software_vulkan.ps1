param(
    [Parameter(Mandatory)]
    [string]$Version,
    [string]$DriverDirectory = 'out/toolchains/windows-swiftshader/runtime',
    [switch]$HostedRunner,
    [switch]$Cleanup
)

$ErrorActionPreference = 'Stop'
$driverKey = 'SOFTWARE\Khronos\Vulkan\Drivers'
$manifest = [IO.Path]::GetFullPath((Join-Path $DriverDirectory 'vk_swiftshader_icd.json'))
if ($Cleanup) {
    if ($env:GITHUB_ACTIONS -eq 'true' -and $env:INFERNUX_CI_REGISTERED_ICD -eq $manifest) {
        $drivers = [Microsoft.Win32.Registry]::LocalMachine.OpenSubKey($driverKey, $true)
        try { $drivers.DeleteValue($manifest, $false) } finally { $drivers.Dispose() }
    }
    return
}
# SDK caches omit the system loader. Keep the driver in its own directory so
# native tests, the installed wheel and the exported game load Vulkan alike.
$loader = Join-Path ([Environment]::SystemDirectory) 'vulkan-1.dll'
if (-not (Test-Path -LiteralPath $loader -PathType Leaf)) {
    ./scripts/setup/install_windows_vulkan.ps1 -Version $Version -Runtime
}
$runtime = Resolve-Path -LiteralPath $DriverDirectory
if (-not (Test-Path -LiteralPath $manifest -PathType Leaf)) {
    throw "SwiftShader manifest is missing from $runtime"
}
if (-not (Test-Path -LiteralPath (Join-Path $runtime 'vk_swiftshader.dll') -PathType Leaf)) {
    throw "SwiftShader driver is missing from $runtime"
}
$env:VK_DRIVER_FILES = $manifest
$env:VK_ICD_FILENAMES = $manifest
# High-integrity processes cannot select a driver via the loader's environment
# overrides. Register only this job's pinned manifest on the disposable VM.
if ($HostedRunner -and $env:GITHUB_ACTIONS -eq 'true' -and $env:GITHUB_ENV) {
    $principal = [Security.Principal.WindowsPrincipal]::new([Security.Principal.WindowsIdentity]::GetCurrent())
    if ($principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
        $drivers = [Microsoft.Win32.Registry]::LocalMachine.CreateSubKey($driverKey)
        try {
            if ($null -eq $drivers.GetValue($manifest)) {
                "INFERNUX_CI_REGISTERED_ICD=$manifest" | Out-File -FilePath $env:GITHUB_ENV -Encoding utf8 -Append
                $drivers.SetValue($manifest, 0, [Microsoft.Win32.RegistryValueKind]::DWord)
                Write-Host "Registered the job's SwiftShader manifest for the elevated Vulkan loader."
            }
        } finally { $drivers.Dispose() }
    }
}
Write-Host "Vulkan loader $((Get-Item -LiteralPath $loader).VersionInfo.FileVersion), manifest $manifest"
python tests/acceptance/validate_vulkan_extensions.py --loader $loader `
    --require VK_KHR_surface --require VK_KHR_win32_surface
if ($LASTEXITCODE -ne 0) { throw "Software Vulkan surface check failed through $loader" }
if ($env:GITHUB_ENV) {
    "VK_DRIVER_FILES=$manifest", "VK_ICD_FILENAMES=$manifest" |
        Out-File -FilePath $env:GITHUB_ENV -Encoding utf8 -Append
}
