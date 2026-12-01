<#
    Configure Windows OpenSSH Server and the ObjectHunter browser dashboard
    for iPad access.
    Run this script from an elevated PowerShell window.
#>

param(
    [int]$WebPort = 8765,
    [switch]$SkipSsh
)

$ErrorActionPreference = 'Stop'

if ($WebPort -lt 1 -or $WebPort -gt 65535) {
    throw "WebPort must be between 1 and 65535: $WebPort"
}

$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$principal = [Security.Principal.WindowsPrincipal]::new($identity)
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'Run setup_windows_remote.ps1 from an elevated Administrator PowerShell window.'
}

if (-not $SkipSsh) {
    $capability = Get-WindowsCapability -Online -Name OpenSSH.Server~~~~0.0.1.0
    if ($capability.State -ne 'Installed') {
        Write-Host 'Installing Windows OpenSSH Server...'
        Add-WindowsCapability -Online -Name OpenSSH.Server~~~~0.0.1.0 | Out-Host
    }

    Set-Service -Name sshd -StartupType Automatic
    Start-Service -Name sshd

    $sshRule = Get-NetFirewallRule -Name 'OpenSSH-Server-In-TCP' -ErrorAction SilentlyContinue
    if (-not $sshRule) {
        New-NetFirewallRule -Name 'OpenSSH-Server-In-TCP' -DisplayName 'OpenSSH Server (sshd)' `
            -Enabled True -Direction Inbound -Protocol TCP -Action Allow -LocalPort 22 -Profile Private | Out-Host
    }
}

Write-Host "Opening ObjectHunter dashboard TCP port $WebPort on the Private firewall profile..."
$webRule = Get-NetFirewallRule -Name 'ObjectHunter-WebDashboard-In-TCP' -ErrorAction SilentlyContinue
if (-not $webRule) {
    New-NetFirewallRule -Name 'ObjectHunter-WebDashboard-In-TCP' -DisplayName 'ObjectHunter web dashboard' `
        -Enabled True -Direction Inbound -Protocol TCP -Action Allow -LocalPort $WebPort -Profile Private | Out-Host
}

Write-Host ''
if (-not $SkipSsh) {
    Write-Host 'Windows SSH server is ready.' -ForegroundColor Green
    Write-Host "Windows username: $env:USERNAME"
    Write-Host 'From the iPad, connect with: ssh <windows-username>@<pc-ip>'
}
Write-Host "ObjectHunter web dashboard is ready on TCP $WebPort." -ForegroundColor Green
Write-Host "From the iPad, open: http://<pc-ip>:$WebPort/"
Write-Host 'For internet-safe access, install Tailscale on both devices and use the PC 100.x.y.z address.'

$ipv4 = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
    Where-Object { $_.IPAddress -notlike '127.*' -and $_.IPAddress -notlike '169.254.*' } |
    Select-Object -ExpandProperty IPAddress -Unique
if ($ipv4) {
    Write-Host 'Local IPv4 addresses:'
    $ipv4 | ForEach-Object { Write-Host "  http://$_`:$WebPort/" }
}
