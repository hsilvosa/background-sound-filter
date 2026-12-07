; VoiceClean per-user Windows x64 installer (Inno Setup 6)
; Compile with: ISCC.exe /DMyAppVersion=0.2.0 /DSourceDir=..\dist\VoiceClean /O..\dist installer\VoiceClean.iss

#ifndef MyAppVersion
  #define MyAppVersion "0.2.0"
#endif

#ifndef SourceDir
  #define SourceDir "..\dist\VoiceClean"
#endif

#define MyAppName "VoiceClean"
#define MyAppPublisher "Hugo Silvosa"
#define MyAppURL "https://github.com/hsilvosa/background-sound-filter"
#define MyAppExeName "voiceclean.exe"

[Setup]
AppId={{8E9B7F5C-4D2A-4A9E-B1F3-7C6D5E4F3A21}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}/issues
AppUpdatesURL={#MyAppURL}/releases
DefaultDirName={localappdata}\Programs\{#MyAppName}
DefaultGroupName={#MyAppName}
AllowNoIcons=yes
LicenseFile=..\LICENSE
OutputDir=..\dist
OutputBaseFilename=VoiceClean-v{#MyAppVersion}-setup-x64
SetupIconFile=..\app\assets\voiceclean.ico
UninstallDisplayIcon={app}\{#MyAppExeName}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
CloseApplications=yes
RestartApplications=no
AppMutex=Local\VoiceClean_SingleInstance_Mutex

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "spanish"; MessagesFile: "compiler:Languages\Spanish.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked
Name: "autostart"; Description: "Start VoiceClean automatically when Windows starts"; GroupDescription: "Startup:"; Flags: unchecked

[Files]
Source: "{#SourceDir}\voiceclean.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#SourceDir}\deepfilter.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#SourceDir}\DeepFilterNet3_onnx.tar.gz"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#SourceDir}\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#SourceDir}\THIRD_PARTY_NOTICES.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#SourceDir}\README.md"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{group}\{cm:UninstallProgram,{#MyAppName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Registry]
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: string; ValueName: "VoiceClean"; ValueData: """{app}\{#MyAppExeName}"""; Flags: uninsdeletevalue; Tasks: autostart

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent
