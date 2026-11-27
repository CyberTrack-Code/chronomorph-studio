$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$env:CHRONOMORPH_NODE = (Get-Command node).Source
$binary = Join-Path $root 'launcher\bin\Release\net10.0-windows\ChronoMorph.exe'
$start = [Diagnostics.ProcessStartInfo]::new()
$start.FileName = $binary
$start.Arguments = '--canary'
$start.WorkingDirectory = $root
$start.UseShellExecute = $false
$start.WindowStyle = [Diagnostics.ProcessWindowStyle]::Hidden
$start.CreateNoWindow = $true
$start.RedirectStandardError = $true
$studio = [Diagnostics.Process]::Start($start)
$diagnostics = $studio.StandardError.ReadToEndAsync()
if (-not $studio.WaitForExit(30000)) {
    $studio.Kill()
    throw 'Native canary exceeded its operation deadline.'
}
if ($studio.ExitCode -ne 0) { throw "Native canary failed with exit $($studio.ExitCode). $($diagnostics.Result)" }
'Native WebView2 bootstrap, synthetic portrait WebGL2 and exact no-edit HD comparison passed.'
