; MirrorCall Windows installer (Inno Setup 6).
; Built automatically by GitHub Actions (.github/workflows/build-windows.yml):
;   ISCC.exe /DAppVersion=0.1.0 /DObsInstaller=path\to\OBS-Studio-x.y.z-Windows-x64-Installer.exe installer.iss
; The customer needs nothing else: Python is inside MirrorCall.exe, and OBS Studio (for the
; virtual camera) is installed silently if it is not already on the PC.

#ifndef AppVersion
  #define AppVersion "0.1.0"
#endif
#ifndef ObsInstaller
  #error Pass /DObsInstaller=<path to the official OBS Studio Windows x64 installer>
#endif

[Setup]
AppId={{6E3B2C1A-7D44-4F2B-9C1E-5A8D0F3B7C21}
AppName=MirrorCall
AppVersion={#AppVersion}
AppVerName=MirrorCall {#AppVersion}
AppPublisher=MirrorCall
AppPublisherURL=https://mirrorcall.site
AppSupportURL=https://mirrorcall.site
AppUpdatesURL=https://mirrorcall.site
DefaultDirName={autopf}\MirrorCall
DefaultGroupName=MirrorCall
DisableProgramGroupPage=yes
OutputDir=Output
OutputBaseFilename=MirrorCall-Setup-{#AppVersion}
Compression=lzma2/max
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
; Administrator rights are needed once, to install the OBS virtual camera driver.
PrivilegesRequired=admin
MinVersion=10.0
LicenseFile=LICENSES.md
UninstallDisplayIcon={app}\MirrorCall.exe
UninstallDisplayName=MirrorCall
VersionInfoVersion={#AppVersion}
VersionInfoCompany=MirrorCall
VersionInfoDescription=MirrorCall installer
CloseApplications=yes

[Files]
Source: "dist\MirrorCall\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion
Source: "LICENSES.md"; DestDir: "{app}"; Flags: ignoreversion
; Pro Pack (optional local GPU engine): its installer script and the face server it runs.
; The 3 GB Pro Pack itself is NOT in this installer; it is downloaded only if the customer chooses it.
Source: "pro_pack\install_pro_pack.ps1"; DestDir: "{app}\pro_pack"; Flags: ignoreversion
Source: "cloudface\*.py"; DestDir: "{app}\cloudface"; Flags: ignoreversion
; OBS Studio installer: copied to a temporary folder only if OBS is missing, deleted afterwards.
Source: "{#ObsInstaller}"; DestDir: "{tmp}"; DestName: "obs-setup.exe"; Flags: deleteafterinstall; Check: NeedsObs

[Icons]
Name: "{group}\MirrorCall"; Filename: "{app}\MirrorCall.exe"
Name: "{group}\MirrorCall website"; Filename: "https://mirrorcall.site"
Name: "{group}\Uninstall MirrorCall"; Filename: "{uninstallexe}"
Name: "{autodesktop}\MirrorCall"; Filename: "{app}\MirrorCall.exe"; Tasks: desktopicon

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"

[UninstallDelete]
; the optional Pro Pack (downloaded later into the user's local app data)
Type: filesandordirs; Name: "{localappdata}\MirrorCall\pro_pack"

[Run]
Filename: "{tmp}\obs-setup.exe"; Parameters: "/S"; StatusMsg: "Installing the MirrorCall camera (OBS Studio). This can take a minute..."; Flags: waituntilterminated; Check: NeedsObs
Filename: "{app}\MirrorCall.exe"; Description: "Start MirrorCall"; Flags: nowait postinstall skipifsilent runasoriginaluser

[Code]
function ObsInstalled(): Boolean;
begin
  Result := RegKeyExists(HKLM64, 'SOFTWARE\OBS Studio')
    or FileExists(ExpandConstant('{commonpf64}\obs-studio\bin\64bit\obs64.exe'));
end;

function NeedsObs(): Boolean;
begin
  Result := not ObsInstalled();
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if (CurStep = ssPostInstall) and (not ObsInstalled()) then
    MsgBox('MirrorCall is installed, but the camera part (OBS Studio) could not be installed.' + #13#10 +
           'Install OBS Studio from https://obsproject.com, then start MirrorCall again.' + #13#10 +
           'Help: https://mirrorcall.site', mbInformation, MB_OK);
end;
