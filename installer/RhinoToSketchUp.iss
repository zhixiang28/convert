; Per-user installer: no administrator rights needed.
; Installs to %LOCALAPPDATA%\Programs\Rhino to SketchUp and adds a Start menu shortcut.
#ifndef AppVersion
  #define AppVersion "1.0.0"
#endif

[Setup]
AppId={{0FD82BE3-267A-4BE4-A391-B936EF6FC9D9}
AppName=Rhino to SketchUp converter
AppVersion={#AppVersion}
AppPublisher=zhixiang28
DefaultDirName={localappdata}\Programs\Rhino to SketchUp
DefaultGroupName=Rhino to SketchUp
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=..\dist
OutputBaseFilename=RhinoToSketchUp-Setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64
ArchitecturesInstallIn64BitMode=x64
UninstallDisplayIcon={app}\RhinoToSketchUp.exe

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Shortcuts:"

[Files]
Source: "..\dist\RhinoToSketchUp.exe"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{userprograms}\Rhino to SketchUp"; Filename: "{app}\RhinoToSketchUp.exe"
Name: "{userdesktop}\Rhino to SketchUp"; Filename: "{app}\RhinoToSketchUp.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\RhinoToSketchUp.exe"; Description: "Open Rhino to SketchUp now"; Flags: nowait postinstall skipifsilent
