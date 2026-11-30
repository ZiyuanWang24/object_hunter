<#
    Configure Windows OpenSSH Server for iPad terminal access.
    Run this script from an elevated PowerShell window.
#>

$ErrorActionPreference = 'Stop'

$capability = Get-WindowsCapability -Online -Name OpenSSH.Server~~~~0.0.1.0
if ($capability.State -ne 'Installed') {
    Write-Host 'Installing Windows OpenSSH Server...'
    Add-WindowsCapability -Online -Name OpenSSH.Server~~~~0.0.1.0 | Out-Host
}

Set-Service -Name sshd -StartupType Automatic
Start-Service -Name sshd

$rule = Get-NetFirewallRule -Name 'OpenSSH-Server-In-TCP' -ErrorAction SilentlyContinue
if (-not $rule) {
    New-NetFirewallRule -Name 'OpenSSH-Server-In-TCP' -DisplayName 'OpenSSH Server (sshd)' `
        -Enabled True -Direction Inbound -Protocol TCP -Action Allow -LocalPort 22 | Out-Host
}

Write-Host ''
Write-Host 'Windows SSH server is ready.' -ForegroundColor Green
Write-Host "Windows username: $env:USERNAME"
Write-Host 'From the iPad, connect with: ssh <windows-username>@<pc-ip>'
Write-Host 'For internet-safe access, install Tailscale on both devices and use the PC 100.x.y.z address.'
