' Ira Voice Assistant - Silent Background Launcher
Option Explicit

Dim WshShell, fso, scriptDir, pythonwPath, agentScript, cmd

Set WshShell = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")

' Establish working directory to the project root
scriptDir = fso.GetParentFolderName(WScript.ScriptFullName)
If scriptDir = "" Then
    scriptDir = "c:\Users\divya\Desktop\ira"
End If

WshShell.CurrentDirectory = scriptDir

' Path to pythonw.exe and agent.py
pythonwPath = scriptDir & "\.venv\Scripts\pythonw.exe"
agentScript = scriptDir & "\agent.py"

' Run pythonw completely hidden (window style 0, non-blocking)
cmd = """" & pythonwPath & """ """ & agentScript & """"
WshShell.Run cmd, 0, False

Set WshShell = Nothing
Set fso = Nothing
