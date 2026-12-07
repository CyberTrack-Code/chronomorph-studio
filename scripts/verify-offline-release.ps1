param(
    [Parameter(Mandatory=$true)][string]$Bundle,
    [Parameter(Mandatory=$true)][ValidateRange(1, 2147483647)][int]$Epoch,
    [switch]$LocalSmokeOnly,
    [switch]$TrustedPointer,
    [switch]$V2Windows,
    [switch]$V2Pairs,
    [switch]$MaximumBlur
)

$ErrorActionPreference = 'Stop'
$bundlePath = (Resolve-Path -LiteralPath $Bundle).Path
$installer = Join-Path $bundlePath 'bootstrap\ChronoMorphInstaller.exe'
$store = Join-Path ([IO.Path]::GetTempPath()) ('ChronoMorph-install-check-' + [Guid]::NewGuid().ToString('N'))
$version = Join-Path $store ([string]$Epoch)
$pending = Join-Path $store ('.pending-' + $Epoch)
$ruleGroup = 'ChronoMorph qualification ' + [Guid]::NewGuid().ToString('N')
$rules = [Collections.Generic.List[string]]::new()
$failures = [Collections.Generic.List[string]]::new()

function Invoke-QualificationGate([string]$Name, [scriptblock]$Check) {
    try {
        & $Check
        "Qualification $Name PASS"
    } catch {
        $failures.Add($Name)
        "Qualification $Name FAIL - $($_.Exception.Message)"
    }
}

function Add-QualificationFirewallRules([string[]]$Programs, [string]$Group, [string[]]$Addresses,
    [Collections.Generic.List[string]]$Names) {
    foreach ($program in $Programs) {
        $rule = New-NetFirewallRule -DisplayName $Group -Group $Group -Program $program -Direction Outbound -Action Block -Enabled True -Profile Any -RemoteAddress $Addresses
        $Names.Add($rule.Name)
    }
}

function Clear-QualificationFirewallRules([string[]]$Names, [string]$Group) {
    foreach ($name in $Names) {
        try { Remove-NetFirewallRule -Name $name } catch { Write-Output $_.Exception.Message }
    }
    # A provider can create a rule and then fail before returning its name.
    $orphans = @(Get-NetFirewallRule -PolicyStore ActiveStore | Where-Object Group -CEQ $Group)
    foreach ($rule in $orphans) {
        try { Remove-NetFirewallRule -Name $rule.Name } catch { Write-Output $_.Exception.Message }
    }
    $remaining = @(Get-NetFirewallRule -PolicyStore ActiveStore | Where-Object Group -CEQ $Group)
    if ($remaining.Count) { throw "$($remaining.Count) rules remain in ActiveStore." }
    'ActiveStore qualification rules for this run: 0'
}

function Invoke-Checked([string]$Executable, [string]$Arguments, [string]$Directory, [int]$Seconds,
    [int]$ExpectedExit = 0, [string]$ExpectedError = '') {
    $start = New-Object Diagnostics.ProcessStartInfo
    $start.FileName = $Executable
    $start.Arguments = $Arguments
    $start.WorkingDirectory = $Directory
    $start.UseShellExecute = $false
    $start.CreateNoWindow = $true
    $start.RedirectStandardOutput = $true
    $start.RedirectStandardError = $true
    $process = [Diagnostics.Process]::Start($start)
    try {
        $stdout = $process.StandardOutput.ReadToEndAsync()
        $stderr = $process.StandardError.ReadToEndAsync()
        if (!$process.WaitForExit($Seconds * 1000)) {
            $process.Kill()
            throw "Timed out: $Executable"
        }
        if ($stdout.Result) { Write-Output $stdout.Result }
        if ($stderr.Result) { Write-Output $stderr.Result }
        if ($process.ExitCode -ne $ExpectedExit -or ($ExpectedError -and !$stderr.Result.Contains($ExpectedError))) {
            throw "$Executable exited $($process.ExitCode) or returned an unexpected diagnostic."
        }
    } finally { $process.Dispose() }
}

function Check-Next([string]$Node, [string]$Directory) {
    $listener = New-Object Net.Sockets.TcpListener([Net.IPAddress]::Loopback, 0)
    $listener.Start()
    $port = ([Net.IPEndPoint]$listener.LocalEndpoint).Port
    $listener.Stop()
    $start = New-Object Diagnostics.ProcessStartInfo
    $start.FileName = $Node
    $start.Arguments = 'server.js'
    $start.WorkingDirectory = $Directory
    $start.UseShellExecute = $false
    $start.CreateNoWindow = $true
    $start.EnvironmentVariables['HOSTNAME'] = '127.0.0.1'
    $start.EnvironmentVariables['PORT'] = [string]$port
    $start.EnvironmentVariables['STUDIO_ORIGIN'] = "http://127.0.0.1:$port"
    $process = [Diagnostics.Process]::Start($start)
    try {
        for ($attempt = 0; $attempt -lt 20; $attempt++) {
            if ($process.HasExited) { throw 'The standalone Next.js server stopped.' }
            try {
                $reply = Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 -Uri "http://127.0.0.1:$port/"
                if ($reply.StatusCode -eq 200 -and $reply.Content -match 'ChronoMorph') {
                    'Packaged Next.js standalone returned the ChronoMorph page on loopback.'
                    return
                }
            } catch [Net.WebException] {
                if ($_.Exception.Response) { throw }
            }
            Start-Sleep -Milliseconds 250
        }
        throw 'No successful standalone Next.js response.'
    } finally {
        if (!$process.HasExited) { $process.Kill(); $process.WaitForExit() }
        $process.Dispose()
    }
}

function Check-BlockedEgress([string]$Node, [string]$Directory) {
    # Use a genuinely routed endpoint. Connections to this machine's own
    # non-loopback address can still be classified as local by Windows.
    $address = '1.1.1.1'
    $port = 443
    $positive = New-Object Net.Sockets.TcpClient
    try {
        if (!$positive.ConnectAsync($address, $port).Wait(4000) -or !$positive.Connected) {
            throw 'No successful external TCP positive control from the test coordinator.'
        }
    } finally { $positive.Dispose() }
    $probe = Join-Path $store 'egress-check.cjs'
    @'
const net = require("node:net");
const socket = net.connect(Number(process.argv[3]), process.argv[2]);
socket.on("connect", () => { console.error("Unexpected non-loopback connection."); process.exit(1); });
socket.on("error", error => {
  if (!["EACCES", "EPERM"].includes(error.code)) { console.error(error.code); process.exit(2); }
  console.log("Signed Node outbound non-loopback connection denied by Windows: " + error.code);
});
socket.setTimeout(4000, () => { console.error("No explicit firewall denial was observed."); process.exit(2); });
'@ | Set-Content -LiteralPath $probe -Encoding ASCII
    Invoke-Checked $Node ('"{0}" {1} {2}' -f $probe, $address, $port) $Directory 10
}

try {
    if (!$LocalSmokeOnly) {
        $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
        if (!([Security.Principal.WindowsPrincipal]$identity).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
            throw 'The outbound firewall qualification requires an elevated Windows PowerShell session.'
        }
        if (Get-NetFirewallProfile | Where-Object { !$_.Enabled }) { throw 'Enable Windows Firewall on each profile for the outbound qualification.' }
        $payload = Join-Path $bundlePath 'payload'
        $programs = @($installer)
        $programs += Get-ChildItem -LiteralPath $payload -Filter '*.exe' -Recurse -File | ForEach-Object {
            $relative = $_.FullName.Substring($payload.Length + 1)
            Join-Path $pending $relative
            Join-Path $version $relative
        }
        $external = @('0.0.0.0-126.255.255.255', '128.0.0.0-255.255.255.255', '::2-ffff:ffff:ffff:ffff:ffff:ffff:ffff:ffff')
        Add-QualificationFirewallRules $programs $ruleGroup $external $rules
        "Enabled $($rules.Count) temporary outbound blocks preserving loopback."
    } else {
        'Running local offline-input smoke only. Host outbound firewall isolation is unverified.'
    }
    foreach ($entry in Get-ChildItem Env:) {
        if ($entry.Name -match '^(CHRONOMORPH_|NODE_PATH$|NODE_OPTIONS$|npm_node_execpath$|PYTHON|PIP_)') {
            Remove-Item -LiteralPath ('Env:' + $entry.Name)
        }
    }
    $env:NEXT_TELEMETRY_DISABLED = '1'
    Invoke-Checked $installer ('"{0}" "{1}"' -f $bundlePath, $store) $bundlePath 600
    $node = Join-Path $version '.runtime\node\node.exe'
    Invoke-QualificationGate 'Packaged browser-host refusal' {
        Invoke-Checked $node '.next/workstation-host.mjs' $version 10 1 'The packaged workstation must start from its native launcher.'
        'Packaged workstation refused ordinary browser-host startup.'
    }
    if (!$LocalSmokeOnly) {
        Invoke-QualificationGate 'Windows Firewall outbound block' { Check-BlockedEgress $node $version }
    }
    Invoke-QualificationGate 'Packaged loopback' {
        if (Test-Path -LiteralPath (Join-Path $version '.runtime\hd-offline\workstation-abi.json')) {
            if ((Test-Path -LiteralPath (Join-Path $version 'server.js')) -or
                (Test-Path -LiteralPath (Join-Path $version '.next\server'))) {
                throw 'The v2 desktop payload contains the developer server or its routes.'
            }
            'Only the native workstation host is packaged. Its loopback and private bootstrap are exercised by the native canary.'
            return
        }
        # Standalone Next may populate route caches. Exercise the signed Node
        # executable with a scratch copy of the server, leaving the install read-only.
        $probeRoot = Join-Path $store 'loopback-check'
        [void](New-Item -ItemType Directory -Path $probeRoot)
        foreach ($entry in '.next', 'node_modules', 'public', 'server.js', 'package.json') {
            Copy-Item -LiteralPath (Join-Path $version $entry) -Destination $probeRoot -Recurse
        }
        Check-Next $node $probeRoot
    }
    $launcher = Join-Path $version 'ChronoMorph.exe'
    $env:CHRONOMORPH_NATIVE_LIVE_HD = '1'
    if ($MaximumBlur) { $env:CHRONOMORPH_NATIVE_MAXIMUM_BLUR = '1' }
    if ($TrustedPointer -or $V2Windows) {
        $env:CHRONOMORPH_NATIVE_PRESENT = '1'
        $env:CHRONOMORPH_NATIVE_TRACE = '1'
        $env:CHRONOMORPH_NATIVE_TRUSTED_POINTER = '1'
        if ($Epoch -ge 10) { $env:CHRONOMORPH_NATIVE_LAYOUT = '1' }
    }
    if ($V2Windows) { $env:CHRONOMORPH_NATIVE_V2_WINDOWS = '1' }
    Invoke-QualificationGate 'Native timing and edited render' {
        $deadline = if ($V2Windows) { 295 } else { 220 }
        Invoke-Checked $launcher '--canary' $version $deadline
    }
    Invoke-QualificationGate 'Standalone GPU AppContainer canary' { Invoke-Checked $launcher '--hd-sandbox-canary 0' $version 120 }
    if ($V2Pairs) {
        Invoke-QualificationGate 'V2 alternating frozen GPU pairs' {
            $env:CHRONOMORPH_NATIVE_V2_PAIRS = '1'
            foreach ($name in 'PRESENT', 'TRACE', 'TRUSTED_POINTER', 'V2_WINDOWS', 'LAYOUT') {
                Remove-Item -LiteralPath ('Env:CHRONOMORPH_NATIVE_' + $name) -ErrorAction SilentlyContinue
            }
            try { Invoke-Checked $launcher '--canary' $version 1170 }
            finally { Remove-Item Env:CHRONOMORPH_NATIVE_V2_PAIRS -ErrorAction SilentlyContinue }
        }
    }
} finally {
    if (!$LocalSmokeOnly) {
        Invoke-QualificationGate 'Windows Firewall cleanup' { Clear-QualificationFirewallRules $rules $ruleGroup }
    }
}
if ($failures.Count) { throw "Qualification failed: $($failures -join ', ')." }
"Installed native edited fixture and GPU diagnostic passed at $version"
