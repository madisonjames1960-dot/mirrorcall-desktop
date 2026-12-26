; MirrorCall Windows installer (Inno Setup 6).
; Built automatically by GitHub Actions (.github/workflows/build-windows.yml):
;   ISCC.exe /DAppVersion=0.1.0 /DObsInstaller=path\to\OBS-Studio-x.y.z-Windows-x64-Installer.exe installer.iss
; The customer needs nothing else: Python is inside MirrorCall.exe, and the camera parts for
; "MirrorCall Camera" are in camera\ (see camera\README.md). OBS Studio is still installed silently
; if it is missing, so call apps already set to "OBS Virtual Camera" keep working.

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
; MirrorCall Camera. Windows 11: the Windows 11 virtual camera part is registered (Windows' camera
; service loads it). Windows 10: the DirectShow camera parts (64-bit and 32-bit apps) are registered.
; Every file is copied on every PC; only the one that fits this Windows is registered. Uninstall
; unregisters them. A part that a call app still has open is replaced after the next restart.
Source: "camera\bin\MirrorCallCameraMF.dll"; DestDir: "{app}\camera"; Flags: ignoreversion restartreplace uninsrestartdelete regserver noregerror; Check: IsWin11
Source: "camera\bin\MirrorCallCameraMF.dll"; DestDir: "{app}\camera"; Flags: ignoreversion restartreplace uninsrestartdelete; Check: not IsWin11
Source: "camera\bin\MirrorCallCamera64.dll"; DestDir: "{app}\camera"; Flags: ignoreversion restartreplace uninsrestartdelete regserver noregerror; Check: not IsWin11
Source: "camera\bin\MirrorCallCamera64.dll"; DestDir: "{app}\camera"; Flags: ignoreversion restartreplace uninsrestartdelete; Check: IsWin11
Source: "camera\bin\MirrorCallCamera32.dll"; DestDir: "{app}\camera"; Flags: ignoreversion restartreplace uninsrestartdelete regserver noregerror 32bit; Check: not IsWin11
Source: "camera\bin\MirrorCallCamera32.dll"; DestDir: "{app}\camera"; Flags: ignoreversion restartreplace uninsrestartdelete 32bit; Check: IsWin11
Source: "camera\README.md"; DestDir: "{app}\camera"; Flags: ignoreversion
; OBS Studio installer: copied to a temporary folder only if OBS is missing, deleted afterwards.
Source: "{#ObsInstaller}"; DestDir: "{tmp}"; DestName: "obs-setup.exe"; Flags: deleteafterinstall; Check: NeedsObs

[Icons]
Name: "{group}\MirrorCall"; Filename: "{app}\MirrorCall.exe"
Name: "{group}\MirrorCall website"; Filename: "https://mirrorcall.site"
Name: "{group}\Uninstall MirrorCall"; Filename: "{uninstallexe}"
Name: "{autodesktop}\MirrorCall"; Filename: "{app}\MirrorCall.exe"; Tasks: desktopicon

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"

[Run]
Filename: "{tmp}\obs-setup.exe"; Parameters: "/S"; StatusMsg: "Installing the MirrorCall camera (OBS Studio). This can take a minute..."; Flags: waituntilterminated; Check: NeedsObs
Filename: "{app}\MirrorCall.exe"; Description: "Start MirrorCall"; Flags: nowait postinstall skipifsilent runasoriginaluser
; After a one-click update from inside MirrorCall (/relaunch=1), open MirrorCall again.
Filename: "{app}\MirrorCall.exe"; Flags: nowait runasoriginaluser; Check: RelaunchAfterUpdate

[Code]
// Windows 11 is build 22000 or newer: it has the Windows 11 virtual camera feature.
function IsWin11(): Boolean;
var
  V: TWindowsVersion;
begin
  GetWindowsVersionEx(V);
  Result := (V.Major > 10) or ((V.Major = 10) and (V.Build >= 22000));
end;

function ObsInstalled(): Boolean;
begin
  Result := RegKeyExists(HKLM64, 'SOFTWARE\OBS Studio')
    or FileExists(ExpandConstant('{commonpf64}\obs-studio\bin\64bit\obs64.exe'));
end;

function RelaunchAfterUpdate(): Boolean;
begin
  Result := WizardSilent() and (ExpandConstant('{param:relaunch|0}') = '1');
end;

function NeedsObs(): Boolean;
begin
  Result := not ObsInstalled();
end;

// The separate MirrorCall Camera helper (for mirrorcall.site) uses the same camera parts. If it is
// still installed after this uninstall, register its copy again so its camera keeps working.
procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Dir: String;
  Code: Integer;
begin
  if CurUninstallStep <> usPostUninstall then exit;
  Dir := ExpandConstant('{commonpf64}\MirrorCall Camera');
  if IsWin11() then begin
    if FileExists(Dir + '\MirrorCallCameraMF.dll') then
      Exec(ExpandConstant('{sys}\regsvr32.exe'), '/s "' + Dir + '\MirrorCallCameraMF.dll"', '', SW_HIDE, ewWaitUntilTerminated, Code);
  end else begin
    if FileExists(Dir + '\MirrorCallCamera64.dll') then
      Exec(ExpandConstant('{sys}\regsvr32.exe'), '/s "' + Dir + '\MirrorCallCamera64.dll"', '', SW_HIDE, ewWaitUntilTerminated, Code);
    if FileExists(Dir + '\MirrorCallCamera32.dll') then
      Exec(ExpandConstant('{syswow64}\regsvr32.exe'), '/s "' + Dir + '\MirrorCallCamera32.dll"', '', SW_HIDE, ewWaitUntilTerminated, Code);
  end;
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if (CurStep = ssPostInstall) and (not ObsInstalled()) then
    MsgBox('MirrorCall is installed, but the camera part (OBS Studio) could not be installed.' + #13#10 +
           'Install OBS Studio from https://obsproject.com, then start MirrorCall again.' + #13#10 +
           'Help: https://mirrorcall.site', mbInformation, MB_OK);
end;
