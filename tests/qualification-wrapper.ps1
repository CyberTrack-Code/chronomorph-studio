# Run the exact production gate collector, process check, and cleanup in a
# separate PowerShell process. Named firewall operations below are fixtures.
$ErrorActionPreference = 'Stop'
$production = Join-Path $PSScriptRoot '..\scripts\verify-offline-release.ps1'
$tokens = $null
$errors = $null
$ast = [Management.Automation.Language.Parser]::ParseFile($production, [ref]$tokens, [ref]$errors)
if ($errors.Count) { throw 'Production verifier could not be parsed.' }
$top = $ast.EndBlock.Statements
$try = @($top | Where-Object { $_ -is [Management.Automation.Language.TryStatementAst] })
$gate = @($try.Body.Statements | Where-Object {
    $_.Extent.Text -match "^Invoke-QualificationGate '(Native timing and edited render|Standalone GPU AppContainer canary)'"
})
$resultCheck = @($top | Where-Object { $_.Extent.Text.StartsWith('if ($failures.Count)') })
$success = @($top | Where-Object { $_.Extent.Text.StartsWith('"Installed native edited fixture') })
$collector = @($top | Where-Object { $_.Extent.Text.StartsWith('function Invoke-QualificationGate(') })
$checked = @($top | Where-Object { $_.Extent.Text.StartsWith('function Invoke-Checked(') })
$firewall = @($top | Where-Object { $_.Extent.Text -match '^function (Add|Clear)-QualificationFirewallRules\(' })
if ($try.Count -ne 1 -or !$try.Finally -or $gate.Count -ne 2 -or $resultCheck.Count -ne 1 -or
    $success.Count -ne 1 -or $collector.Count -ne 1 -or $checked.Count -ne 1 -or $firewall.Count -ne 2) {
    throw 'The production wrapper structure changed. Update the fixture boundaries.'
}
$shim = @'
$ErrorActionPreference = 'Stop'
$LocalSmokeOnly = $false
$failures = [Collections.Generic.List[string]]::new()
$rules = @('test-a', 'test-b')
$ruleGroup = 'synthetic fixture'
$version = $PWD
$launcher = 'unused'
$script:removed = [Collections.Generic.List[string]]::new()
function Remove-NetFirewallRule([string]$Name) {
    $script:removed.Add($Name)
}
function Get-NetFirewallRule([string]$PolicyStore) {
    if ($PolicyStore -ne 'ActiveStore' -or !$script:removed.Contains('test-a') -or !$script:removed.Contains('test-b')) {
        throw 'Unexpected mock cleanup order.'
    }
    if ($env:CHRONOMORPH_WRAPPER_FIXTURE -eq 'cleanup') {
        [pscustomobject]@{Name = 'persistent-rule'; Group = $ruleGroup}
    }
    if ($env:CHRONOMORPH_WRAPPER_FIXTURE -eq 'cleanup-cmdlet') { Write-Error 'Injected ActiveStore query error.' }
}
function Invoke-Checked([string]$Executable, [string]$Arguments, [string]$Directory, [int]$Seconds) {
    $subgate = if ($Arguments -eq '--canary') { 'native' } else { 'gpu' }
    if ($subgate -eq 'native' -and $env:CHRONOMORPH_WRAPPER_FIXTURE -eq 'native-timeout') {
        Invoke-ProductionChecked 'powershell.exe' '-NoProfile -NonInteractive -Command "Start-Sleep -Seconds 5"' $Directory 1
        return
    }
    if ($subgate -eq 'native' -and $env:CHRONOMORPH_WRAPPER_FIXTURE -eq 'native-diagnostic') {
        Invoke-ProductionChecked $env:ComSpec '/d /c exit 0' $Directory $Seconds 0 'Required qualification diagnostic'
        return
    }
    $exit = if ($env:CHRONOMORPH_WRAPPER_FIXTURE -eq $subgate) { 7 } else { 0 }
    Invoke-ProductionChecked $env:ComSpec "/d /c exit $exit" $Directory $Seconds
}
'@
$program = @(
    $shim
    $collector.Extent.Text
    $firewall.Extent.Text
    $checked.Extent.Text.Replace('function Invoke-Checked(', 'function Invoke-ProductionChecked(')
    'try {'
    $gate.Extent.Text
    '} finally'
    $try.Finally.Extent.Text
    $resultCheck.Extent.Text
    $success.Extent.Text
) -join "`n"
$encoded = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($program))
$cases = @{
    native = 'Native timing and edited render'
    gpu = 'Standalone GPU AppContainer canary'
    cleanup = 'Windows Firewall cleanup'
    'native-timeout' = 'Native timing and edited render'
    'native-diagnostic' = 'Native timing and edited render'
    'cleanup-cmdlet' = 'Windows Firewall cleanup'
}
$saved = $env:CHRONOMORPH_WRAPPER_FIXTURE
try {
    foreach ($case in 'control', 'native', 'gpu', 'cleanup', 'native-timeout', 'native-diagnostic', 'cleanup-cmdlet') {
        $env:CHRONOMORPH_WRAPPER_FIXTURE = $case
        $start = New-Object Diagnostics.ProcessStartInfo('powershell.exe',
            "-NoProfile -NonInteractive -EncodedCommand $encoded")
        $start.UseShellExecute = $false
        $start.CreateNoWindow = $true
        $start.RedirectStandardOutput = $true
        $start.RedirectStandardError = $true
        $process = [Diagnostics.Process]::Start($start)
        try {
            $stdout = $process.StandardOutput.ReadToEndAsync()
            $stderr = $process.StandardError.ReadToEndAsync()
            if (!$process.WaitForExit(15000)) { $process.Kill(); throw 'Wrapper fixture timed out.' }
            $out = $stdout.GetAwaiter().GetResult()
            $err = $stderr.GetAwaiter().GetResult()
            if ($case -eq 'control') {
                if ($process.ExitCode -ne 0 -or $out -notmatch 'Installed native edited fixture') {
                    throw "Control failed. $out $err"
                }
            } else {
                $required = "Qualification failed: $($cases[$case])."
                if ($process.ExitCode -ne 1 -or !$err.Contains($required) -or
                    $out.Contains('Installed native edited fixture') -or
                    $out -notmatch 'Qualification Standalone GPU AppContainer canary (PASS|FAIL)' -or
                    $out -notmatch 'Qualification Windows Firewall cleanup (PASS|FAIL)') {
                    throw "Failure was not contained ($case). $out $err"
                }
            }
            [pscustomobject]@{case = $case; exit = $process.ExitCode; output = $out.Trim()} | ConvertTo-Json -Compress
        } finally { $process.Dispose() }
    }
} finally { $env:CHRONOMORPH_WRAPPER_FIXTURE = $saved }

$cleanupFixture = @'
$group = 'ChronoMorph qualification test-owned'
$addresses = @('192.0.2.1')
$programs = @('case-one.exe', 'case-two.exe', 'case-three.exe')
$names = [Collections.Generic.List[string]]::new()
$active = @{
    unrelated = [pscustomobject]@{Name = 'unrelated'; Group = 'Other firewall rules'}
    otherRun = [pscustomobject]@{Name = 'otherRun'; Group = 'ChronoMorph qualification different-run'}
}
$creationFault = $null
function New-NetFirewallRule($DisplayName, $Group, $Program, $Direction, $Action, $Enabled, $Profile, $RemoteAddress) {
    if ($Program -eq 'case-two.exe') {
        if ($case -eq 'orphan-rule-sweep') {
            $active[$Program] = [pscustomobject]@{Name = $Program; Group = $Group}
        }
        throw 'Injected firewall provider creation failure.'
    }
    $rule = [pscustomobject]@{Name = $Program; Group = $Group}
    $active[$Program] = $rule
    $rule
}
function Get-NetFirewallRule($PolicyStore) {
    if ($PolicyStore -ne 'ActiveStore') { throw 'Wrong fixture policy store.' }
    $active.Values
}
function Remove-NetFirewallRule($Name) {
    if (!$active.ContainsKey($Name) -or $active[$Name].Group -cne $group) {
        throw "Removal outside this run: $Name"
    }
    $active.Remove($Name)
}
try {
    Add-QualificationFirewallRules $programs $group $addresses $names
} catch {
    $creationFault = $_.Exception.Message
} finally {
    $before = @($active.Values | Where-Object Group -CEQ $group).Count
    $cleanup = Clear-QualificationFirewallRules $names $group
}
$wanted = if ($case -eq 'orphan-rule-sweep') { 2 } else { 1 }
if ($creationFault -ne 'Injected firewall provider creation failure.' -or
    $names.Count -ne 1 -or $before -ne $wanted -or $active.Count -ne 2 -or
    !$active.ContainsKey('unrelated') -or !$active.ContainsKey('otherRun') -or
    $cleanup -ne 'ActiveStore qualification rules for this run: 0') {
    throw "Firewall transaction fixture did not verify: $case"
}
[pscustomobject]@{case = $case; recorded = $names.Count; activeBeforeCleanup = $before;
    activeAfterCleanup = 0; unrelatedPreserved = 2; creationFailurePreserved = $true} | ConvertTo-Json -Compress
'@
foreach ($case in 'partial-rule-creation-rollback', 'orphan-rule-sweep') {
    & ([scriptblock]::Create(($firewall.Extent.Text -join "`n") + "`n" + $cleanupFixture))
}
