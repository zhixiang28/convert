; Per-user installer: no administrator rights needed.
; Installs to %LOCALAPPDATA%\Programs\Rhino File Convertor and adds a Start menu shortcut.
#ifndef AppVersion
  #define AppVersion "1.0.0"
#endif

[Setup]
AppId={{0FD82BE3-267A-4BE4-A391-B936EF6FC9D9}
AppName=Rhino File Convertor
AppVersion={#AppVersion}
AppPublisher=zhixiang28
DefaultDirName={localappdata}\Programs\Rhino File Convertor
UsePreviousAppDir=no
DefaultGroupName=Rhino File Convertor
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=..\dist
OutputBaseFilename=RhinoFileConvertor-Setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64
ArchitecturesInstallIn64BitMode=x64
UninstallDisplayIcon={app}\RhinoFileConvertor.exe

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Shortcuts:"

[Files]
Source: "..\dist\RhinoFileConvertor.exe"; DestDir: "{app}"; Flags: ignoreversion

[InstallDelete]
; clean up the earlier "Rhino to SketchUp" build if it was installed
Type: files; Name: "{userprograms}\Rhino to SketchUp.lnk"
Type: files; Name: "{userdesktop}\Rhino to SketchUp.lnk"
Type: filesandordirs; Name: "{localappdata}\Programs\Rhino to SketchUp"

[Icons]
Name: "{userprograms}\Rhino File Convertor"; Filename: "{app}\RhinoFileConvertor.exe"
Name: "{userdesktop}\Rhino File Convertor"; Filename: "{app}\RhinoFileConvertor.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\RhinoFileConvertor.exe"; Description: "Open Rhino File Convertor now"; Flags: nowait postinstall skipifsilent
