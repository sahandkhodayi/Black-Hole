$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
    throw "Node.js and npm are required. Install the current Node.js LTS release first."
}

if (-not (Test-Path "node_modules")) {
    npm install
    if ($LASTEXITCODE -ne 0) { throw "npm install failed." }
}

$projectPath = $PSScriptRoot
Start-Process powershell -ArgumentList @(
    "-NoExit",
    "-Command",
    "Set-Location '$projectPath'; npm run dev"
)
Start-Sleep -Seconds 3
Start-Process "http://127.0.0.1:5173"
