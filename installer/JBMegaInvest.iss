; Inno Setup script: JB MegaInvest v5.0 MEGA (Windows 10/11 x64, установка для текущего пользователя)
; Сборка: installer\..\tools\build_exe.py  (или вручную ISCC.exe installer\JBMegaInvest.iss)
; Требует onedir-сборку PyInstaller в ..\dist\JB MegaInvest\

#define MyAppName "JB MegaInvest"
#define MyAppVersion "5.0.0"
#define MyAppPublisher "Djygas"
#define MyAppURL "https://github.com/Djygas/jb-megainvest"
#define MyAppExeName "JB MegaInvest.exe"

[Setup]
AppId={{E3B9E5C2-7A4D-4B6F-9C1A-8F2D5A6B7C40}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} v5.0 MEGA ({#MyAppVersion})
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
AppUpdatesURL={#MyAppURL}
VersionInfoVersion=5.0.0.0
VersionInfoProductName={#MyAppName}
VersionInfoProductVersion=5.0.0
VersionInfoDescription=JB MegaInvest v5.0 MEGA - Investment Forecaster Setup
DefaultDirName={localappdata}\Programs\JB MegaInvest
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=..\dist_installer
OutputBaseFilename=JBMegaInvest-Setup-{#MyAppVersion}
SetupIconFile=..\assets\mega.ico
UninstallDisplayIcon={app}\{#MyAppExeName}
UninstallDisplayName={#MyAppName}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
CloseApplications=yes
RestartApplications=no
AppMutex=JBMegaInvestMutexV5

[Languages]
Name: "russian"; MessagesFile: "compiler:Languages\Russian.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "..\dist\JB MegaInvest\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\{#MyAppExeName}"
Name: "{group}\{cm:UninstallProgram,{#MyAppName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}"
