<#
    Make the installed standalone OpenAI Codex CLI available in local and
    Windows OpenSSH PowerShell sessions. This does not touch Codex auth,
    history, or SSH/Tailscale configuration.
#>

$ErrorActionPreference = 'Stop'
$codexDir = Join-Path $env:LOCALAPPDATA 'Programs\OpenAI\Codex\bin'
$codexExe = Join-Path $codexDir 'codex.exe'
if (-not (Test-Path -LiteralPath $codexExe)) {
    throw "Standalone Codex executable not found: $codexExe"
}

# Preserve every existing user PATH entry and add Codex once.
$userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
$parts = @($userPath -split ';' | Where-Object { $_.Trim() })
if (-not ($parts | Where-Object { $_.TrimEnd('\') -ieq $codexDir.TrimEnd('\') })) {
    $parts += $codexDir
}
$newUserPath = ($parts | Select-Object -Unique) -join ';'
[Environment]::SetEnvironmentVariable('Path', $newUserPath, 'User')
$env:Path = "$codexDir;$env:Path"

# The current profile is downloaded from OneDrive and may be blocked by
# RemoteSigned. Unblock only this profile and append an idempotent PATH line.
$profiles = @($PROFILE.CurrentUserAllHosts, $PROFILE.CurrentUserCurrentHost) | Select-Object -Unique
$profileLine = '$codexDir = Join-Path $env:LOCALAPPDATA ''Programs\OpenAI\Codex\bin''; if ($env:Path -notlike "*$codexDir*") { $env:Path = "$codexDir;$env:Path" }'
foreach ($profilePath in $profiles) {
    if (-not $profilePath) { continue }
    $profileDir = Split-Path -Parent $profilePath
    if (-not (Test-Path -LiteralPath $profileDir)) { New-Item -ItemType Directory -Path $profileDir -Force | Out-Null }
    if (-not (Test-Path -LiteralPath $profilePath)) { New-Item -ItemType File -Path $profilePath -Force | Out-Null }
    Unblock-File -LiteralPath $profilePath -ErrorAction SilentlyContinue
    if (-not (Select-String -LiteralPath $profilePath -SimpleMatch -Pattern 'OpenAI\Codex\bin' -Quiet)) {
        Add-Content -LiteralPath $profilePath -Value $profileLine -Encoding utf8
    }
}

& $codexExe --version
