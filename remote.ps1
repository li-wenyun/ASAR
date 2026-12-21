param(
    [Parameter(Position = 0)]
    [string]$Action,

    [Parameter(Position = 1, ValueFromRemainingArguments = $true)]
    [string[]]$Command
)

$ErrorActionPreference = "Stop"

$RemoteHost = $env:ASAR_REMOTE_HOST
$RemoteDir  = $env:ASAR_REMOTE_DIR
$ProjectDir = $PSScriptRoot

if ($Action -and ($RemoteHost -notmatch '^[A-Za-z0-9_][A-Za-z0-9_.@-]*$' -or
                  $RemoteDir -notmatch '^/[A-Za-z0-9_./-]+$')) {
    throw "Set ASAR_REMOTE_HOST to an SSH alias and ASAR_REMOTE_DIR to the absolute project path."
}


function Check-RemoteTrackedChanges {
    Write-Host "==> Checking remote tracked files..."

    $changes = ssh $RemoteHost `
        "cd $RemoteDir && git status --short --untracked-files=no"

    if ($LASTEXITCODE -ne 0) {
        throw "Failed to check remote git status."
    }

    if ($changes) {
        Write-Host ""
        Write-Host "Remote tracked files have modifications:"
        Write-Host $changes
        Write-Host ""
        throw "Refusing to overwrite remote tracked changes."
    }
}


function Sync-Code {
    Write-Host "==> Syncing code to $RemoteHost..."

    Check-RemoteTrackedChanges

    Push-Location $ProjectDir

    $FileList = Join-Path $env:TEMP "asar-remote-files.txt"

    try {
        # Include local source changes, leaving datasets and checkpoints in place.
        $files = git ls-files -co --exclude-standard -- '*.py' '*.sh' '*.ps1'

        [System.IO.File]::WriteAllLines(
            $FileList,
            $files,
            (New-Object System.Text.UTF8Encoding($false))
        )

        rclone copy `
            $ProjectDir `
            ":sftp:$RemoteDir" `
            --sftp-ssh "ssh $RemoteHost" `
            --sftp-shell-type unix `
            --files-from $FileList `
            --no-traverse

        if ($LASTEXITCODE -ne 0) {
            throw "rclone failed."
        }

        Write-Host "==> Sync complete."
    }
    finally {
        Remove-Item $FileList -ErrorAction SilentlyContinue
        Pop-Location
    }
}


switch ($Action) {

    "sync" {
        Sync-Code
    }


    "gpu" {
        ssh $RemoteHost "nvidia-smi"
    }


    "status" {
        Write-Host "=== LOCAL ==="
        Push-Location $ProjectDir
        git status --short
        git rev-parse --short HEAD
        Pop-Location

        Write-Host ""
        Write-Host "=== REMOTE ==="
        ssh $RemoteHost `
            "cd $RemoteDir && git status --short && git rev-parse --short HEAD"
    }


    "shell" {
        ssh -t $RemoteHost "cd $RemoteDir && bash"
    }


    "run" {
        if (-not $Command) {
            throw 'Usage: .\remote.ps1 run "command"'
        }

        Sync-Code

        $Cmd = $Command -join " "

        Write-Host ""
        Write-Host "==> Remote command:"
        Write-Host $Cmd
        Write-Host ""

        ssh -t $RemoteHost "cd $RemoteDir && $Cmd"
    }


    default {
        Write-Host @"

Usage:

  .\remote.ps1 sync
  .\remote.ps1 gpu
  .\remote.ps1 status
  .\remote.ps1 shell
  .\remote.ps1 run "COMMAND"

Examples:

  .\remote.ps1 gpu
  .\remote.ps1 status
  .\remote.ps1 run "pwd"
  .\remote.ps1 run "python --version"
  .\remote.ps1 run "python steer_vector.py --help"

"@
    }
}
