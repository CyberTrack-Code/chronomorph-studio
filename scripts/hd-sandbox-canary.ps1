param([Parameter(Mandatory)][ValidateRange(0,31)][int] $GpuOrdinal)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$start = [Diagnostics.ProcessStartInfo]::new()
$start.FileName = Join-Path $root 'launcher\bin\Release\net10.0-windows\ChronoMorph.exe'
$start.Arguments = "--hd-sandbox-canary $GpuOrdinal"
$start.WorkingDirectory = $root
$start.UseShellExecute = $false
$start.CreateNoWindow = $true
$start.RedirectStandardOutput = $true
$start.RedirectStandardError = $true
$canary = [Diagnostics.Process]::Start($start)
try {
    $output = $canary.StandardOutput.ReadToEndAsync()
    $diagnostics = $canary.StandardError.ReadToEndAsync()
    $completed = $canary.WaitForExit(115000)
    if (-not $completed) { $canary.Kill($true); $canary.WaitForExit() }
    $output.Result.TrimEnd()
    $diagnostics.Result.TrimEnd()
    if (-not $completed) { throw 'GPU sandbox canary exceeded its deadline.' }
    if ($canary.ExitCode -ne 0) { throw ('GPU sandbox canary exited with 0x{0:X8}.' -f $canary.ExitCode) }
} finally {
    $canary.Dispose()
}
