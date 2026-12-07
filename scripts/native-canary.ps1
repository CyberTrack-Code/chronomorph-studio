$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$env:CHRONOMORPH_NODE = (Get-Command node).Source
$binary = Join-Path $root 'launcher\bin\Release\net10.0-windows\ChronoMorph.exe'
$start = [Diagnostics.ProcessStartInfo]::new()
$start.FileName = $binary
$start.Arguments = '--canary'
$start.WorkingDirectory = $root
$start.UseShellExecute = $false
$start.WindowStyle = if ($env:CHRONOMORPH_NATIVE_PRESENT -eq '1') {
    [Diagnostics.ProcessWindowStyle]::Normal
} else {
    [Diagnostics.ProcessWindowStyle]::Hidden
}
$start.CreateNoWindow = $true
$start.RedirectStandardError = $true
$live = $env:CHRONOMORPH_NATIVE_LIVE_HD -eq '1'
$pairs = $live -and $env:CHRONOMORPH_NATIVE_V2_PAIRS -eq '1'
$runs = 0
if ($live -and $env:CHRONOMORPH_NATIVE_SOAK_RUNS) {
    if (-not [int]::TryParse($env:CHRONOMORPH_NATIVE_SOAK_RUNS, [ref]$runs) -or $runs -lt 1 -or $runs -gt 50) {
        throw 'The native soak run count must be between 1 and 50.'
    }
}
$studio = [Diagnostics.Process]::Start($start)
if ($runs -gt 0 -or $pairs) {
    $timer = [Diagnostics.Stopwatch]::StartNew()
    $limit = 30000 + $(if ($pairs) { 19 } else { $runs }) * 175000
    $pending = $studio.StandardError.ReadLineAsync()
    while ($timer.ElapsedMilliseconds -lt $limit) {
        if (-not $pending.Wait(250)) { continue }
        $line = $pending.Result
        if ($null -eq $line) { break }
        $line
        $pending = $studio.StandardError.ReadLineAsync()
    }
    if (-not $studio.WaitForExit(1000)) {
        $studio.Kill()
        throw 'Native render qualification exceeded its operation deadline.'
    }
    if ($studio.ExitCode -ne 0) { throw "Native render qualification failed with exit $($studio.ExitCode)." }
    return
}
$diagnostics = $studio.StandardError.ReadToEndAsync()
$timeout = if ($live) { 205000 } else { 30000 }
if (-not $studio.WaitForExit($timeout)) {
    $studio.Kill()
    throw 'Native canary exceeded its operation deadline.'
}
if ($studio.ExitCode -ne 0) { throw "Native canary failed with exit $($studio.ExitCode). $($diagnostics.Result)" }
'Native WebView2 bootstrap, gallery DOM, synthetic portrait WebGL2 and exact no-edit HD comparison passed.'
if ($live) { $diagnostics.Result }
