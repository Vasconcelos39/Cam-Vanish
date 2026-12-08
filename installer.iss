; Instalador do Cam Vanish (Inno Setup 6). O build.bat chama: ISCC /DAppVersion=x.y.z installer.iss
#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif

[Setup]
AppId={{6C3E2B7A-5D1F-4C8E-9A3B-CA3F0A11E7D2}
AppName=Cam Vanish
AppVersion={#AppVersion}
AppPublisher=Vasconcelos39
AppPublisherURL=https://github.com/Vasconcelos39/Cam-Vanish
DefaultDirName={localappdata}\Programs\CamVanish
DefaultGroupName=Cam Vanish
DisableProgramGroupPage=yes
; instala só pro usuário: não pede senha de administrador
PrivilegesRequired=lowest
OutputDir=dist
OutputBaseFilename=CamVanish-Setup
SetupIconFile=build\camvanish.ico
UninstallDisplayIcon={app}\CamVanish.exe
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern

[Languages]
Name: "pt"; MessagesFile: "compiler:Languages\BrazilianPortuguese.isl"

[Tasks]
Name: "desktopicon"; Description: "Criar atalho na área de trabalho"; Flags: unchecked

[Files]
Source: "dist\CamVanish\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\Cam Vanish"; Filename: "{app}\CamVanish.exe"
Name: "{group}\Desinstalar Cam Vanish"; Filename: "{uninstallexe}"
Name: "{userdesktop}\Cam Vanish"; Filename: "{app}\CamVanish.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\CamVanish.exe"; Description: "Abrir o Cam Vanish agora"; Flags: nowait postinstall skipifsilent
