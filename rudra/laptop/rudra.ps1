# rudra.ps1 - lets Claude run commands on Param Rudra through YOUR ssh login, while this window is open.
#
#   Start (PowerShell, in this folder):   powershell -ExecutionPolicy Bypass -File .\rudra.ps1
#   Stop:                                 Ctrl+C (or close the window)
#
# What it does, and nothing else:
#   * every few seconds it looks in .\rudra\queue\ for files Claude wrote there, oldest first
#       NNNN-name.sh    -> runs that script ON RUDRA:  ssh -p 4422 ldls-iiitd@paramrudra.iuac.res.in bash -s < file
#       NNNN-name.pull  -> copies each listed Rudra path into .\rudra\down\NNNN-name\   (scp)
#       NNNN-name.push  -> copies "localfile remotedir" lines from .\rudra\up\ to Rudra  (scp)
#   * it saves the output in .\rudra\out\ (NNNN-name.out / .err / .rc) and moves the file to .\rudra\queue\done\
#   * it never runs anything on this laptop: queue files only ever reach Rudra through ssh/scp.
# Every command is printed here before it runs, so you can watch.  Connections that time out before login
# are retried.  If this file changes, it restarts itself (Claude may improve it while you watch).  -Interactive: ssh may ask for your key's
# passphrase each time (only needed if your key has one and no ssh-agent holds it).
param([switch]$Interactive, [int]$PollSeconds = 3)
$ErrorActionPreference = 'Stop'
$Rudra = 'ldls-iiitd@paramrudra.iuac.res.in'
$Port = '4422'
$Root = Join-Path $PSScriptRoot 'rudra'
$Queue = Join-Path $Root 'queue'; $Done = Join-Path $Queue 'done'
$Out = Join-Path $Root 'out'; $Up = Join-Path $Root 'up'; $Down = Join-Path $Root 'down'
foreach ($d in @($Queue, $Done, $Out, $Up, $Down)) { New-Item -ItemType Directory -Force -Path $d | Out-Null }
$Common = @('-o', 'ConnectTimeout=30', '-o', 'ServerAliveInterval=30', '-o', 'ServerAliveCountMax=6')
if (-not $Interactive) { $Common = @('-o', 'BatchMode=yes') + $Common }

function Invoke-Logged([string]$exe, [string[]]$argv, [string]$stdin, [string]$name, [int]$timeout) {
    # Rudra's login node is busy: a connection that times out before login is retried (nothing ran yet)
    for ($try = 1; $try -le 5; $try++) {
        $rc = Invoke-Once $exe $argv $stdin $name $timeout
        $err = ''
        if (Test-Path (Join-Path $Out "$name.err")) { $err = [IO.File]::ReadAllText((Join-Path $Out "$name.err")) }
        if ($rc -ne 255 -or $err -notmatch 'banner exchange|Connection timed out|Connection reset|Connection refused|kex_exchange') { return $rc }
        Write-Host "  connection to Rudra failed before login (try $try of 5); retrying in 30 s" -ForegroundColor DarkYellow
        Start-Sleep -Seconds 30
    }
    return $rc
}

function Invoke-Once([string]$exe, [string[]]$argv, [string]$stdin, [string]$name, [int]$timeout) {
    $o = Join-Path $Out "$name.out"; $e = Join-Path $Out "$name.err"
    $sp = @{ FilePath = $exe; ArgumentList = $argv; RedirectStandardOutput = $o; RedirectStandardError = $e;
             NoNewWindow = $true; PassThru = $true }
    if ($stdin) { $sp.RedirectStandardInput = $stdin }
    $p = Start-Process @sp
    $null = $p.Handle                      # keeps ExitCode readable after exit
    if (-not $p.WaitForExit($timeout * 1000)) { try { $p.Kill() } catch {} ; return 124 }
    $p.WaitForExit()
    return $p.ExitCode
}

Write-Host "rudra.ps1: watching $Queue  (Ctrl+C to stop)" -ForegroundColor Cyan
$Self = (Get-Item $PSCommandPath).LastWriteTime
while ($true) {
    if ((Get-Item $PSCommandPath).LastWriteTime -ne $Self) {      # Claude updated this script: restart it
        Write-Host "rudra.ps1 was updated; restarting it" -ForegroundColor Cyan
        $a = @('-ExecutionPolicy', 'Bypass', '-File', $PSCommandPath); if ($Interactive) { $a += '-Interactive' }
        & powershell @a
        exit
    }
    Set-Content -Path (Join-Path $Root 'alive.txt') -Value (Get-Date -Format o)
    $items = Get-ChildItem -Path $Queue -File | Where-Object { $_.Extension -in '.sh', '.pull', '.push' } | Sort-Object Name
    foreach ($f in $items) {
        $name = $f.BaseName
        $text = [IO.File]::ReadAllText($f.FullName)
        $timeout = 1800
        if ($text -match '(?m)^# timeout: (\d+)') { $timeout = [int]$Matches[1] }
        Write-Host ""
        Write-Host ("[{0}] {1}  (timeout {2}s)" -f (Get-Date -Format 'HH:mm:ss'), $f.Name, $timeout) -ForegroundColor Yellow
        Write-Host $text -ForegroundColor DarkGray
        $rc = 0
        try {
            if ($f.Extension -eq '.sh') {
                $rc = Invoke-Logged 'ssh' (@('-p', $Port) + $Common + @($Rudra, 'bash', '-s')) $f.FullName $name $timeout
            } elseif ($f.Extension -eq '.pull') {
                $dest = Join-Path $Down $name; New-Item -ItemType Directory -Force -Path $dest | Out-Null
                foreach ($line in ($text -split "`n" | Where-Object { $_.Trim() -and -not $_.StartsWith('#') })) {
                    $rc = Invoke-Logged 'scp' (@('-P', $Port, '-r') + $Common + @("${Rudra}:$($line.Trim())", $dest)) $null "$name" $timeout
                    if ($rc -ne 0) { break }
                }
            } else {
                foreach ($line in ($text -split "`n" | Where-Object { $_.Trim() -and -not $_.StartsWith('#') })) {
                    $parts = $line.Trim() -split '\s+'
                    $src = Join-Path $Up $parts[0]
                    $rc = Invoke-Logged 'scp' (@('-P', $Port) + $Common + @($src, "${Rudra}:$($parts[1])")) $null "$name" $timeout
                    if ($rc -ne 0) { break }
                }
            }
        } catch { Set-Content -Path (Join-Path $Out "$name.err") -Value $_.ToString(); $rc = 255 }
        Set-Content -Path (Join-Path $Out "$name.rc") -Value $rc
        Move-Item -Force -Path $f.FullName -Destination (Join-Path $Done $f.Name)
        $color = 'Green'; if ($rc -ne 0) { $color = 'Red' }
        Write-Host ("[{0}] {1} finished, exit {2}" -f (Get-Date -Format 'HH:mm:ss'), $f.Name, $rc) -ForegroundColor $color
    }
    Start-Sleep -Seconds $PollSeconds
}
