param(
    [Parameter(Mandatory)]
    [string]$Version,
    [string]$DriverDirectory = 'out/toolchains/windows-swiftshader/runtime'
)

$ErrorActionPreference = 'Stop'
# SDK caches omit the system loader. Keep the driver in its own directory so
# native tests, the installed wheel and the exported game load Vulkan alike.
$loader = Join-Path ([Environment]::SystemDirectory) 'vulkan-1.dll'
if (-not (Test-Path -LiteralPath $loader -PathType Leaf)) {
    ./scripts/setup/install_windows_vulkan.ps1 -Version $Version -Runtime
}
$runtime = Resolve-Path -LiteralPath $DriverDirectory
$manifest = (Get-Item -LiteralPath (Join-Path $runtime 'vk_swiftshader_icd.json')).FullName
if (-not (Test-Path -LiteralPath (Join-Path $runtime 'vk_swiftshader.dll') -PathType Leaf)) {
    throw "SwiftShader driver is missing from $runtime"
}
$env:VK_DRIVER_FILES = $manifest
$env:VK_ICD_FILENAMES = $manifest
python tests/acceptance/validate_vulkan_extensions.py --loader $loader `
    --require VK_KHR_surface --require VK_KHR_win32_surface
if ($LASTEXITCODE -ne 0) { throw "Software Vulkan surface check failed through $loader" }
if ($env:GITHUB_ENV) {
    "VK_DRIVER_FILES=$manifest", "VK_ICD_FILENAMES=$manifest" |
        Out-File -FilePath $env:GITHUB_ENV -Encoding utf8 -Append
}
