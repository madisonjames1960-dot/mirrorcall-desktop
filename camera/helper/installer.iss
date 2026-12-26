; MirrorCall Camera (helper for mirrorcall.site), Inno Setup 6.
; Built by GitHub Actions: ISCC.exe /DAppVersion=1.0.0 camera\helper\installer.iss
; Installs a small program that adds "MirrorCall Camera" to Windows and lets mirrorcall.site send its
; live look into it. Same camera parts as the MirrorCall desktop app (camera\bin).

#ifndef AppVersion
  #define AppVersion "1.0.0"
#endif

[Setup]
AppId={{9B3C7E21-5A4D-4C8B-A1F0-3E6D2B7C9A15}
AppName=MirrorCall Camera
AppVersion={#AppVersion}
AppVerName=MirrorCall Camera {#AppVersion}
AppPublisher=MirrorCall
AppPublisherURL=https://mirrorcall.site
AppSupportURL=https://mirrorcall.site
DefaultDirName={autopf}\MirrorCall Camera
DisableProgramGroupPage=yes
DisableDirPage=yes
OutputDir=..\..\Output
OutputBaseFilename=MirrorCall-Camera-Setup-{#AppVersion}
Compression=lzma2/max
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
; Administrator rights are needed once, to register the camera with Windows.
PrivilegesRequired=admin
MinVersion=10.0.17763
UninstallDisplayIcon={app}\MirrorCallCamera.exe
UninstallDisplayName=MirrorCall Camera
VersionInfoVersion={#AppVersion}
VersionInfoCompany=MirrorCall
VersionInfoDescription=MirrorCall Camera installer
CloseApplications=yes
RestartApplications=no

[Files]
Source: "bin\Release\net48\MirrorCallCamera.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "bin\Release\net48\MirrorCallCamera.exe.config"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist
; Windows 11 camera part is registered on Windows 11, the DirectShow parts on Windows 10.
Source: "..\bin\MirrorCallCameraMF.dll"; DestDir: "{app}"; Flags: ignoreversion restartreplace uninsrestartdelete regserver noregerror; Check: IsWin11
Source: "..\bin\MirrorCallCameraMF.dll"; DestDir: "{app}"; Flags: ignoreversion restartreplace uninsrestartdelete; Check: not IsWin11
Source: "..\bin\MirrorCallCamera64.dll"; DestDir: "{app}"; Flags: ignoreversion restartreplace uninsrestartdelete regserver noregerror; Check: not IsWin11
Source: "..\bin\MirrorCallCamera64.dll"; DestDir: "{app}"; Flags: ignoreversion restartreplace uninsrestartdelete; Check: IsWin11
Source: "..\bin\MirrorCallCamera32.dll"; DestDir: "{app}"; Flags: ignoreversion restartreplace uninsrestartdelete regserver noregerror 32bit; Check: not IsWin11
Source: "..\bin\MirrorCallCamera32.dll"; DestDir: "{app}"; Flags: ignoreversion restartreplace uninsrestartdelete 32bit; Check: IsWin11
Source: "README.txt"; DestDir: "{app}"; Flags: ignoreversion isreadme
Source: "..\mf\LICENSE"; DestDir: "{app}\licences"; DestName: "VCamSample-LICENSE.txt"; Flags: ignoreversion
Source: "..\ds\LICENSE"; DestDir: "{app}\licences"; DestName: "softcam-LICENSE.txt"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\MirrorCall Camera"; Filename: "{app}\MirrorCallCamera.exe"

[Registry]
; Start with Windows (next to the clock), so call apps always list the camera.
Root: HKLM; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: string; ValueName: "MirrorCall Camera"; ValueData: """{app}\MirrorCallCamera.exe"" --tray"; Flags: uninsdeletevalue
; The website's "Start MirrorCall Camera" button. The link's text is never passed to the program.
Root: HKCR; Subkey: "mirrorcall-camera"; ValueType: string; ValueData: "URL:MirrorCall Camera"; Flags: uninsdeletekey
Root: HKCR; Subkey: "mirrorcall-camera"; ValueType: string; ValueName: "URL Protocol"; ValueData: ""
Root: HKCR; Subkey: "mirrorcall-camera\DefaultIcon"; ValueType: string; ValueData: """{app}\MirrorCallCamera.exe"",0"
Root: HKCR; Subkey: "mirrorcall-camera\shell\open\command"; ValueType: string; ValueData: """{app}\MirrorCallCamera.exe"""

[Run]
Filename: "{app}\MirrorCallCamera.exe"; Description: "Start MirrorCall Camera"; Flags: nowait postinstall runasoriginaluser

[UninstallRun]
Filename: "{sys}\taskkill.exe"; Parameters: "/F /IM MirrorCallCamera.exe"; Flags: runhidden; RunOnceId: "StopHelper"

[Code]
function IsWin11(): Boolean;
var
  V: TWindowsVersion;
begin
  GetWindowsVersionEx(V);
  Result := (V.Major > 10) or ((V.Major = 10) and (V.Build >= 22000));
end;

// The MirrorCall desktop app uses the same camera parts. If it is still installed after this
// uninstall, register its copy again so its camera keeps working.
procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Dir: String;
  Code: Integer;
begin
  if CurUninstallStep <> usPostUninstall then exit;
  Dir := ExpandConstant('{commonpf64}\MirrorCall\camera');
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
