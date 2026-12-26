# Build the MirrorCall Camera parts (Windows, Visual Studio 2022 or newer with C++).
#   powershell -ExecutionPolicy Bypass -File camera\build.ps1
# Output in camera\bin:
#   MirrorCallCameraMF.dll   Windows 11 virtual camera source (64-bit; loaded by Windows' camera service)
#   MirrorCallCamera64.dll   DirectShow camera for 64-bit apps (Windows 10)
#   MirrorCallCamera32.dll   DirectShow camera for 32-bit apps (Windows 10)
param([string]$Config = "Release")
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw "Visual Studio with C++ is not installed" }
$msbuild = Join-Path $vs "MSBuild\Current\Bin\MSBuild.exe"
$line = & $vswhere -latest -products * -property catalog_productLineVersion
$toolset = if ([int]$line -ge 2026) { "v145" } else { "v143" }
"Visual Studio $line at $vs (toolset $toolset)"

$nuget = (Get-Command nuget.exe -ErrorAction SilentlyContinue).Source
if (-not $nuget) {
  $nuget = Join-Path $env:TEMP "nuget.exe"
  if (-not (Test-Path $nuget)) { Invoke-WebRequest "https://dist.nuget.org/win-x86-commandline/latest/nuget.exe" -OutFile $nuget }
}
& $nuget restore "$root\mf\packages.config" -PackagesDirectory "$root\packages" -NonInteractive
if ($LASTEXITCODE -ne 0) { throw "NuGet restore failed" }

function Build($proj, $platform, $solutionDir) {
  & $msbuild $proj /m /nologo /v:minimal "/p:Configuration=$Config" "/p:Platform=$platform" "/p:PlatformToolset=$toolset" "/p:SolutionDir=$solutionDir"
  if ($LASTEXITCODE -ne 0) { throw "Build failed: $proj ($platform)" }
}
Build "$root\mf\MirrorCallCameraMF.vcxproj" "x64" "$root\mf\"
Build "$root\ds\src\softcam\softcam.vcxproj" "x64" "$root\ds\"
Build "$root\ds\src\softcam\softcam.vcxproj" "Win32" "$root\ds\"

New-Item "$root\bin" -ItemType Directory -Force | Out-Null
Copy-Item "$root\mf\x64\$Config\MirrorCallCameraMF.dll" "$root\bin\MirrorCallCameraMF.dll" -Force
Copy-Item "$root\ds\x64\$Config\softcam.dll" "$root\bin\MirrorCallCamera64.dll" -Force
Copy-Item "$root\ds\Win32\$Config\softcam.dll" "$root\bin\MirrorCallCamera32.dll" -Force
Get-ChildItem "$root\bin\*.dll" | ForEach-Object { "{0}  {1:N0} KB  {2}" -f $_.Name, ($_.Length / 1KB), (Get-FileHash $_ -Algorithm SHA256).Hash }
