<#
  MirrorCall Pro Pack installer - photo-real LivePortrait on this computer's NVIDIA graphics card.

  Customers don't run this by hand: MirrorCall -> Upgrades -> "Install Pro Pack" starts it.
  It downloads about 3 GB (private Python, PyTorch with CUDA, LivePortrait, model files) into
  -Dest (default %LOCALAPPDATA%\MirrorCall\pro_pack). Nothing is installed system-wide, and it
  never touches any other Python on the computer. Every download is checked before use.

  -Cpu   : install the processor-only version (for automatic tests; far too slow for calls).
#>
param(
    [string]$Dest = "$env:LOCALAPPDATA\MirrorCall\pro_pack",
    [string]$AppDir = (Split-Path -Parent $PSScriptRoot),
    [switch]$Cpu,
    [switch]$NoPause
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"          # makes Invoke-WebRequest much faster
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$PyVersion = "3.11.9"
$PyZipSha256 = "009D6BF7E3B2DDCA3D784FA09F90FE54336D5B60F0E0F305C37F400BF83CFD3B"
$LpCommit = "9b294b3d0536135442ea73cb01e6cb3ca7029dd3"     # the LivePortrait version MirrorCall is tested with
$Torch = "torch==2.5.1"
$HfBase = "https://huggingface.co/KwaiVGI/LivePortrait/resolve/main/liveportrait"
# model files (MIT licence) and their SHA-256, so a damaged or changed file is never used.
# (They are loaded with Python's pickle, so this check also stops a tampered file from running code.)
$Weights = [ordered]@{
    "base_models/appearance_feature_extractor.pth"        = "5279BB8654293DBDF327030B397F107237DD9212FB11DD75B83DFB635211CEB5";
    "base_models/motion_extractor.pth"                     = "251E6A94AD667A1D0C69526D292677165110EF7F0CF0F6D199F0E414E8AA0CA5";
    "base_models/spade_generator.pth"                      = "4780AFC7909A9F84E24C01D73B31A555EF651521A1FE3B2429BD04534D992AEE";
    "base_models/warping_module.pth"                       = "2F61A6F265FE344F14132364859A78BDBBC2068577170693DA57FB96D636E282";
    "retargeting_models/stitching_retargeting_module.pth"  = "3652D5A3F95099141A56986AADDEC92FADF0A73C87A20FAC9A2C07C32B28B611";
}

$Log = Join-Path $env:TEMP "MirrorCall-ProPack-install.log"
function Say($msg) { Write-Host $msg; Add-Content -Path $Log -Value ("{0}  {1}" -f (Get-Date -Format "HH:mm:ss"), $msg) }
function Fail($msg) {
    Say ""
    Say "PRO PACK NOT INSTALLED: $msg"
    Say "Nothing else on your computer was changed. Details: $Log"
    if (-not $NoPause) { Read-Host "Press Enter to close" | Out-Null }
    exit 1
}
function Download($url, $file, $sha) {
    for ($i = 1; $i -le 3; $i++) {
        try {
            Invoke-WebRequest -Uri $url -OutFile $file -UseBasicParsing
            break
        } catch {
            if ($i -eq 3) { Fail "Download failed ($url). Check your internet connection and try again." }
            Say "   download interrupted, retrying ($i/3)..."
            Start-Sleep -Seconds 5
        }
    }
    $got = (Get-FileHash -Algorithm SHA256 $file).Hash
    Say ("   sha256 {0}  {1}" -f $got, (Split-Path -Leaf $file))
    if ($sha -and $got -ne $sha) { Fail "A downloaded file did not match its checksum ($url)." }
}

Set-Content -Path $Log -Value "MirrorCall Pro Pack install $(Get-Date)"
Say "=== MirrorCall Pro Pack ==="
Say "Installing into: $Dest"
if (-not (Test-Path (Join-Path $AppDir "cloudface\server.py"))) { Fail "MirrorCall's files were not found in $AppDir. Reinstall MirrorCall." }

# ---- 1. checks ----
Say "[1/7] Checking this computer"
$drive = (Get-Item (Split-Path -Qualifier ([IO.Path]::GetFullPath($Dest)))).PSDrive
$freeGb = [math]::Round((Get-PSDrive $drive.Name).Free / 1GB, 1)
if ($freeGb -lt 10) { Fail "Not enough free disk space: $freeGb GB free, 10 GB needed." }
if (-not $Cpu) {
    try { $gpu = (& nvidia-smi --query-gpu=name,memory.total --format=csv,noheader) 2>$null } catch { $gpu = $null }
    if (-not $gpu) { Fail "No working NVIDIA graphics card found. Install the latest NVIDIA driver, then try again." }
    Say "   graphics: $gpu"
}

$Work = Join-Path $Dest "_installing"
if (Test-Path $Dest) { Remove-Item -Recurse -Force $Dest }      # a fresh, complete install every time
New-Item -ItemType Directory -Force -Path $Work | Out-Null

# ---- 2. private Python ----
Say "[2/7] Private Python $PyVersion (only for MirrorCall Pro)"
$zip = Join-Path $Work "python.zip"
Download "https://www.python.org/ftp/python/$PyVersion/python-$PyVersion-embed-amd64.zip" $zip $PyZipSha256
$Py = Join-Path $Dest "python"
Expand-Archive -Path $zip -DestinationPath $Py -Force
$pth = Get-ChildItem $Py -Filter "python*._pth" | Select-Object -First 1
# allow packages, and let it find the face server (..\app) - nothing else
Set-Content -Path $pth.FullName -Value @("python311.zip", ".", "Lib\site-packages", "..\app", "import site")
$PyExe = Join-Path $Py "python.exe"
Download "https://bootstrap.pypa.io/get-pip.py" (Join-Path $Work "get-pip.py") $null
& $PyExe (Join-Path $Work "get-pip.py") --no-warn-script-location -q
if ($LASTEXITCODE -ne 0) { Fail "Could not set up the private Python." }

# ---- 3. PyTorch ----
if ($Cpu) { $idx = "https://download.pytorch.org/whl/cpu"; Say "[3/7] PyTorch (processor-only test version)" }
else { $idx = "https://download.pytorch.org/whl/cu121"; Say "[3/7] PyTorch with NVIDIA CUDA (about 2.5 GB - this is the long part)" }
& $PyExe -m pip install -q --no-warn-script-location $Torch --index-url $idx
if ($LASTEXITCODE -ne 0) { Fail "Could not download PyTorch." }

# ---- 4. other parts ----
Say "[4/7] Other parts"
& $PyExe -m pip install -q --no-warn-script-location "numpy==1.26.4" "opencv-python-headless==4.10.0.84" `
    "scipy==1.13.1" "pyyaml==6.0.2" "rich==13.7.1" "aiohttp==3.14.5"
if ($LASTEXITCODE -ne 0) { Fail "Could not download the other parts." }

# ---- 5. LivePortrait code ----
Say "[5/7] LivePortrait engine (MIT licence)"
$lpZip = Join-Path $Work "lp.zip"
Download "https://github.com/KlingTeam/LivePortrait/archive/$LpCommit.zip" $lpZip $null
Expand-Archive -Path $lpZip -DestinationPath $Work -Force
Move-Item (Join-Path $Work "LivePortrait-$LpCommit") (Join-Path $Dest "LivePortrait")

# ---- 6. model files ----
Say "[6/7] AI model files (about 500 MB)"
foreach ($rel in $Weights.Keys) {
    $out = Join-Path $Dest ("LivePortrait\pretrained_weights\liveportrait\" + ($rel -replace "/", "\"))
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $out) | Out-Null
    Say "   $rel"
    Download "$HfBase/$rel" $out $Weights[$rel]
}

# ---- 7. face server + check ----
Say "[7/7] Face server and a final check"
New-Item -ItemType Directory -Force -Path (Join-Path $Dest "app\cloudface") | Out-Null
Copy-Item (Join-Path $AppDir "cloudface\*.py") (Join-Path $Dest "app\cloudface") -Force
$env:LIVEPORTRAIT_DIR = Join-Path $Dest "LivePortrait"
$check = & $PyExe -c "import torch, cv2, aiohttp, yaml, rich, scipy; import cloudface.server; print('cuda' if torch.cuda.is_available() else 'cpu', torch.__version__)"
if ($LASTEXITCODE -ne 0) { Fail "The installed parts did not start correctly." }
Say "   $check"
if ((-not $Cpu) -and (-not ($check -like "cuda*"))) { Fail "PyTorch cannot use the NVIDIA card. Update the NVIDIA driver, then install the Pro Pack again." }

Remove-Item -Recurse -Force $Work
# pack.json is written LAST: MirrorCall only uses the Pro Pack when the whole install finished
$manifest = @{ version = 1; python = "python\python.exe"; app_dir = "app"; liveportrait_dir = "LivePortrait";
               torch = $Torch; device = $(if ($Cpu) { "cpu" } else { "cuda" }); installed = (Get-Date -Format "s") }
$manifest | ConvertTo-Json | Set-Content -Path (Join-Path $Dest "pack.json") -Encoding UTF8
Say ""
Say "PRO PACK INSTALLED. Go back to MirrorCall -> Upgrades and click 'Test Pro on this computer'."
if (-not $NoPause) { Read-Host "Press Enter to close" | Out-Null }
exit 0
