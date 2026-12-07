using System.Diagnostics;
using System.ComponentModel;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using Microsoft.Web.WebView2.Core;
using Microsoft.Web.WebView2.WinForms;

namespace ChronoMorph;

internal static class Program
{
    private const string VerificationStatus = "Verifying the ChronoMorph installation";

    [STAThread]
    private static void Main(string[] args)
    {
        if (InstalledPayload.Required) Directory.SetCurrentDirectory(AppContext.BaseDirectory);
        if (args.Length == 1 && args[0] == "rgb1024")
        {
            Environment.ExitCode = MediaChild.Run(args[0]).GetAwaiter().GetResult();
            return;
        }
        if (args.Length == 2 && args[0] == "--hd-sandbox-canary" && int.TryParse(args[1], out int ordinal) && ordinal is >= 0 and <= 31)
        {
            try
            {
                if (InstalledPayload.Required) InstalledPayload.Verify(AppContext.BaseDirectory);
                Environment.ExitCode = HdSandbox.RunCanary(Directory.GetCurrentDirectory(), ordinal.ToString()).GetAwaiter().GetResult();
            }
            catch (Exception error) { Console.Error.WriteLine(error.Message); Environment.ExitCode = 2; }
            return;
        }
        if (args.SequenceEqual(new[] { "--hd-render" }))
        {
            try { Environment.ExitCode = HdSandbox.RunRender(Directory.GetCurrentDirectory()).GetAwaiter().GetResult(); }
            catch (Exception error) { Console.Error.WriteLine(error.Message); Environment.ExitCode = 2; }
            return;
        }
        bool canary = args.SequenceEqual(new[] { "--canary" });
        bool verifyOnly = InstalledPayload.Required && args.SequenceEqual(new[] { "--verify-installation" });
        if (args.Length > 0 && !canary && !verifyOnly) { Environment.ExitCode = 2; return; }
        if (!verifyOnly) ApplicationConfiguration.Initialize();
        if (InstalledPayload.Required)
        {
            try
            {
                if (canary || verifyOnly)
                {
                    Console.Error.WriteLine(VerificationStatus);
                    InstalledPayload.Verify(AppContext.BaseDirectory);
                }
                else if (!VerifyWithStartupStatus()) return;
            }
            catch (Exception error)
            {
                string message = "Installed release verification failed: " + error.Message;
                Console.Error.WriteLine(message);
                if (!canary && !verifyOnly)
                    MessageBox.Show(message, "ChronoMorph could not start", MessageBoxButtons.OK, MessageBoxIcon.Error);
                Environment.ExitCode = 2;
                return;
            }
            if (verifyOnly) return;
            foreach (string name in Environment.GetEnvironmentVariables().Keys.Cast<string>())
                if (name.StartsWith("WEBVIEW2_", StringComparison.OrdinalIgnoreCase))
                    Environment.SetEnvironmentVariable(name, null);
        }
        if (canary) Environment.ExitCode = 1;
        using (var host = Process.GetCurrentProcess()) host.PriorityClass = ProcessPriorityClass.High;
        Application.Run(new StudioWindow(canary));
    }

    private static bool VerifyWithStartupStatus()
    {
        using var status = new Form
        {
            Text = "ChronoMorph",
            ClientSize = new Size(390, 126),
            FormBorderStyle = FormBorderStyle.FixedDialog,
            StartPosition = FormStartPosition.CenterScreen,
            MinimizeBox = false,
            MaximizeBox = false,
            BackColor = Color.White,
        };
        status.Controls.Add(new Label
        {
            AutoSize = true, Location = new Point(20, 19), Text = VerificationStatus,
            ForeColor = Color.FromArgb(8, 47, 73),
        });
        status.Controls.Add(new Label
        {
            AutoSize = true, Location = new Point(20, 46),
            Text = "Checking the release signature and installed files…",
        });
        status.Controls.Add(new ProgressBar
        {
            Location = new Point(20, 79), Size = new Size(350, 14),
            Style = ProgressBarStyle.Marquee, MarqueeAnimationSpeed = 24,
            AccessibleName = VerificationStatus,
        });
        Exception? failure = null;
        status.Shown += async (_, _) =>
        {
            Console.Error.WriteLine(VerificationStatus);
            try { await Task.Run(() => InstalledPayload.Verify(AppContext.BaseDirectory)); }
            catch (Exception error) { failure = error; }
            if (status.Visible) status.DialogResult = failure is null ? DialogResult.OK : DialogResult.Abort;
        };
        var result = status.ShowDialog();
        if (result == DialogResult.Abort && failure is not null) throw failure;
        return result == DialogResult.OK;
    }
}

internal sealed partial class StudioWindow : Form
{
    private readonly WebView2 view = new() { Dock = DockStyle.Fill, Visible = false };
    private readonly string root = Path.GetFullPath(Directory.GetCurrentDirectory());
    private readonly string profile = Path.Combine(Path.GetTempPath(), "ChronoMorph-" + Guid.NewGuid().ToString("N"));
    private readonly CancellationTokenSource lifetime = new();
    private readonly bool canary;
    private readonly bool liveHdCanary;
    private Process? server;
    private DecoderSandbox? decoderSandbox;
    private HdSandbox? hdSandbox;
    private Uri? page;
    private string? bootstrap;
    private ulong navigation;
    private bool delivered;
    private bool closing;
    private bool canaryGpuRestarted;
    private string[]? canaryProofs;
    private volatile bool canaryProofLeaked;
    private int pairedAdmissionMiB = -1;
    private bool PairedCanary => liveHdCanary && Environment.GetEnvironmentVariable("CHRONOMORPH_NATIVE_V2_PAIRS") == "1";

    protected override bool ShowWithoutActivation => canary;

    public StudioWindow(bool canary)
    {
        this.canary = canary;
        liveHdCanary = canary && Environment.GetEnvironmentVariable("CHRONOMORPH_NATIVE_LIVE_HD") == "1";
        Text = "ChronoMorph Studio";
        LocationChanged += (_, _) => ShowRefreshNotice();
        Width = 1450;
        Height = 920;
        MinimumSize = new Size(680, 520);
        Controls.Add(view);
        if (canary)
        {
            ShowInTaskbar = false;
            Enabled = false;
            if (liveHdCanary)
            {
                StartPosition = FormStartPosition.Manual;
                if (Environment.GetEnvironmentVariable("CHRONOMORPH_NATIVE_PRESENT") == "1")
                {
                    var primary = Screen.PrimaryScreen?.WorkingArea ?? SystemInformation.VirtualScreen;
                    Location = new Point(primary.Left + 48, primary.Top + 48);
                    Enabled = true;
                    TopMost = true;
                    Shown += (_, _) => Activate();
                }
                else
                {
                    var desktop = SystemInformation.VirtualScreen;
                    Location = new Point(desktop.Right + Width, desktop.Top);
                }
            }
            Load += Open;
        }
        else Shown += Open;
        FormClosing += Stop;
    }

    private async void Open(object? sender, EventArgs args)
    {
        try
        {
            uint? refresh = ShowRefreshNotice();
            if (liveHdCanary && Environment.GetEnvironmentVariable("CHRONOMORPH_NATIVE_PRESENT") == "1")
            {
                if (refresh is null or < 60)
                    throw new InvalidOperationException("The visible 60 Hz qualification requires an active display at 60 Hz or faster.");
                Console.Error.WriteLine($"Native display qualification: {refresh} Hz.");
            }
            string runtime = InstalledPayload.Required ? RuntimeFolder() :
                Path.GetFullPath(Environment.GetEnvironmentVariable("CHRONOMORPH_WEBVIEW_RUNTIME") ?? RuntimeFolder());
            if (!File.Exists(Path.Combine(runtime, "msedgewebview2.exe")))
                throw new InvalidOperationException("The fixed WebView2 runtime is missing.");
            await StartServer(lifetime.Token);
            const string flags = "--disable-background-networking --disable-component-update --disable-sync --no-first-run";
            var options = new CoreWebView2EnvironmentOptions(canary
                ? flags + " --disable-background-timer-throttling --disable-renderer-backgrounding --disable-backgrounding-occluded-windows"
                : flags);
            var environment = await CoreWebView2Environment.CreateAsync(runtime, profile, options);
            var controller = environment.CreateCoreWebView2ControllerOptions();
            controller.IsInPrivateModeEnabled = true;
            await view.EnsureCoreWebView2Async(environment, controller);
            lifetime.Token.ThrowIfCancellationRequested();
            await Configure(environment);
        }
        catch (OperationCanceledException) when (closing) { }
        catch (Exception error)
        {
            if (!closing)
            {
                if (canary) Console.Error.WriteLine(error.GetType().Name + " 0x" + error.HResult.ToString("X8") + " " + error.Message);
                else
                    MessageBox.Show(this, error.Message, "ChronoMorph could not start", MessageBoxButtons.OK, MessageBoxIcon.Error);
                Close();
            }
        }
    }

    private uint? ShowRefreshNotice()
    {
        uint? refresh = DisplayRefresh.ForScreen(Screen.FromControl(this));
        Text = refresh is < 60 ? $"ChronoMorph Studio · {refresh} Hz display" : "ChronoMorph Studio";
        return refresh;
    }

    private string RuntimeFolder()
    {
        string bundled = Path.Combine(root, ".runtime", "webview2");
        if (InstalledPayload.Required || File.Exists(Path.Combine(bundled, "msedgewebview2.exe"))) return bundled;
        return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFilesX86),
            "Microsoft", "EdgeWebView", "Application", "158.0.4370.45");
    }

    private async Task StartServer(CancellationToken cancellation)
    {
        string bundledNode = Path.Combine(root, ".runtime", "node", "node.exe");
        string node = InstalledPayload.Required ? bundledNode : Path.GetFullPath(
            Environment.GetEnvironmentVariable("CHRONOMORPH_NODE") ??
            Environment.GetEnvironmentVariable("npm_node_execpath") ?? bundledNode);
        string entry = Path.Combine(root, ".next", "workstation-host.mjs");
        if (!File.Exists(node) || !File.Exists(entry))
            throw new InvalidOperationException("The offline Node runtime or built workstation is missing.");
        var info = new ProcessStartInfo(node)
        {
            WorkingDirectory = root, UseShellExecute = false, CreateNoWindow = true,
            RedirectStandardInput = true, RedirectStandardOutput = true, RedirectStandardError = true
        };
        info.ArgumentList.Add(entry);
        info.Environment.Clear();
        foreach (string name in new[] { "SystemRoot", "WINDIR", "TEMP", "TMP", "USERPROFILE", "LOCALAPPDATA" })
        {
            if (Environment.GetEnvironmentVariable(name) is string value) info.Environment[name] = value;
        }
        decoderSandbox = new DecoderSandbox(root, node);
        info.Environment["CHRONOMORPH_MEDIA_LAUNCHER"] = Environment.ProcessPath!;
        info.Environment["CHRONOMORPH_DECODER_ROOT"] = decoderSandbox.Root;
        info.Environment["CHRONOMORPH_DECODER_PROFILE"] = decoderSandbox.Profile;
        string gpuRoot = Path.Combine(root, ".runtime", "hd-offline");
        if (File.Exists(Path.Combine(gpuRoot, "python", "python.exe")))
        {
            hdSandbox = new HdSandbox(gpuRoot);
            info.Environment["CHRONOMORPH_HD_PROFILE"] = hdSandbox.Profile;
            info.Environment["CHRONOMORPH_HD_CACHE"] = hdSandbox.Cache;
        }
        if (canary) info.Environment["CHRONOMORPH_MEDIA_DIAGNOSTICS"] = "1";
        if (liveHdCanary) info.Environment["CHRONOMORPH_HD_DIAGNOSTICS"] = "1";
        if (PairedCanary)
            info.Environment["CHRONOMORPH_HD_PAIR_PROBE"] = "1";
        server = Process.Start(info) ?? throw new InvalidOperationException("The private server could not start.");
        server.ErrorDataReceived += (_, args) =>
        {
            if (!canary || args.Data is not string line) return;
            const string memoryPrefix = "trace vram=";
            if (PairedCanary && line.StartsWith(memoryPrefix, StringComparison.Ordinal))
            {
                using var memory = JsonDocument.Parse(line[memoryPrefix.Length..]);
                Volatile.Write(ref pairedAdmissionMiB, memory.RootElement.GetProperty("baselineMiB").GetInt32());
            }
            if (canaryProofs?.Any(proof => line.Contains(proof, StringComparison.Ordinal)) == true)
            {
                canaryProofLeaked = true;
                return;
            }
            Console.Error.WriteLine(line);
        };
        server.BeginErrorReadLine();
        using var deadline = CancellationTokenSource.CreateLinkedTokenSource(cancellation);
        deadline.CancelAfter(TimeSpan.FromSeconds(10));
        byte[] authority = RandomNumberGenerator.GetBytes(32);
        try
        {
            await server.StandardInput.BaseStream.WriteAsync(authority, deadline.Token);
            await server.StandardInput.BaseStream.FlushAsync(deadline.Token);
            string message = await server.StandardOutput.ReadLineAsync(deadline.Token)
                ?? throw new InvalidOperationException("The private server could not open its bootstrap pipe.");
            using var decoded = JsonDocument.Parse(message);
            var body = decoded.RootElement;
            string? origin = body.GetProperty("origin").GetString();
            string? bearer = body.GetProperty("bearer").GetString(), csrf = body.GetProperty("csrf").GetString();
            if (origin is null || !LoopbackOrigin().IsMatch(origin) ||
                !Uri.TryCreate(origin, UriKind.Absolute, out page) || page.Port is < 1 or > 65535 ||
                !body.TryGetProperty("boot", out var boot) ||
                !string.Equals(boot.GetString(), Convert.ToHexStringLower(HMACSHA256.HashData(authority, Encoding.ASCII.GetBytes(origin))),
                    StringComparison.Ordinal) ||
                !Proof().IsMatch(bearer ?? "") || !Proof().IsMatch(csrf ?? ""))
                throw new InvalidOperationException("The private server supplied an invalid bootstrap record.");
            if (canary) canaryProofs = [bearer!, csrf!];
            bootstrap = JsonSerializer.Serialize(new { origin, bearer, csrf });
        }
        finally { CryptographicOperations.ZeroMemory(authority); }
    }

    private async Task Configure(CoreWebView2Environment environment)
    {
        CoreWebView2 web = view.CoreWebView2;
        environment.ProcessInfosChanged += (_, _) =>
        {
            if (!closing) SetPresentationPriorities(environment);
        };
        SetPresentationPriorities(environment);
        web.Settings.AreHostObjectsAllowed = false;
        web.Settings.AreDevToolsEnabled = false;
        web.Settings.AreDefaultContextMenusEnabled = false;
        web.Settings.AreBrowserAcceleratorKeysEnabled = false;
        web.Settings.AreDefaultScriptDialogsEnabled = false;
        web.Settings.IsStatusBarEnabled = false;
        web.Settings.IsZoomControlEnabled = false;
        web.Settings.IsPasswordAutosaveEnabled = false;
        web.Settings.IsGeneralAutofillEnabled = false;
        web.Settings.IsBuiltInErrorPageEnabled = false;
        web.NewWindowRequested += (_, args) => args.Handled = true;
        web.FrameNavigationStarting += (_, args) => args.Cancel = true;
        web.PermissionRequested += (_, args) => args.State = CoreWebView2PermissionState.Deny;
        web.DownloadStarting += (_, args) => { args.Cancel = true; args.Handled = true; };
        web.NavigationStarting += (_, args) =>
        {
            if (navigation != 0 || !string.Equals(args.Uri, page!.AbsoluteUri, StringComparison.Ordinal))
            {
                args.Cancel = true;
                return;
            }
            navigation = args.NavigationId;
        };
        web.AddWebResourceRequestedFilter("*", CoreWebView2WebResourceContext.All, CoreWebView2WebResourceRequestSourceKinds.All);
        web.WebResourceRequested += (_, args) =>
        {
            var prefix = page!.GetLeftPart(UriPartial.Authority) + "/";
            if (!args.Request.Uri.StartsWith(prefix, StringComparison.Ordinal))
                args.Response = environment.CreateWebResourceResponse(Stream.Null, 403, "Offline workstation", "");
        };
        if (PairedCanary)
        {
            using var script = new StreamReader(typeof(StudioWindow).Assembly.GetManifestResourceStream("ChronoMorph.FullSignalPortrait")!);
            string fixture = (await script.ReadToEndAsync()).Trim();
            await web.AddScriptToExecuteOnDocumentCreatedAsync("(" + fixture.Replace("export default ", "", StringComparison.Ordinal) + ")()");
        }
        web.WebMessageReceived += (_, args) =>
        {
            if (delivered || navigation == 0 || bootstrap is null ||
                !string.Equals(args.Source, page!.AbsoluteUri, StringComparison.Ordinal) ||
                !string.Equals(web.Source, page.AbsoluteUri, StringComparison.Ordinal)) return;
            try
            {
                if (args.TryGetWebMessageAsString() != "bootstrap-ready") return;
            }
            catch (ArgumentException) { return; }
            delivered = true;
            web.PostWebMessageAsJson(bootstrap);
            bootstrap = null;
            if (canary) _ = SyntheticCanary(web);
        };
        web.ProcessFailed += (_, failure) =>
        {
            if (canary) Console.Error.WriteLine($"WebView2 process event {failure.ProcessFailedKind} {failure.Reason} 0x{failure.ExitCode:X8}");
            if (failure.ProcessFailedKind == CoreWebView2ProcessFailedKind.GpuProcessExited)
            {
                canaryGpuRestarted = true;
                return;
            }
            if (failure.ProcessFailedKind == CoreWebView2ProcessFailedKind.UtilityProcessExited) return;
            Close();
        };
        view.Visible = true;
        web.Navigate(page!.AbsoluteUri);
    }

    private static Dictionary<CoreWebView2ProcessKind, List<ProcessPriorityClass>> SetPresentationPriorities(
        CoreWebView2Environment environment)
    {
        var priorities = new Dictionary<CoreWebView2ProcessKind, List<ProcessPriorityClass>>();
        // WebView2 scopes these process IDs to this workstation's private profile.
        foreach (var info in environment.GetProcessInfos())
        {
            if (info.Kind is not (CoreWebView2ProcessKind.Browser or CoreWebView2ProcessKind.Renderer or CoreWebView2ProcessKind.Gpu))
                continue;
            if (!priorities.TryGetValue(info.Kind, out var entries))
                priorities.Add(info.Kind, entries = []);
            try
            {
                using var process = Process.GetProcessById(info.ProcessId);
                if (process.PriorityClass != ProcessPriorityClass.High)
                    process.PriorityClass = ProcessPriorityClass.High;
                entries.Add(process.PriorityClass);
            }
            catch (Win32Exception) { entries.Add(ProcessPriorityClass.Normal); }
            catch (InvalidOperationException) { }
            catch (ArgumentException) { }
        }
        return priorities;
    }

    private async Task SyntheticCanary(CoreWebView2 web)
    {
        try
        {
            const string open = """
                (() => {
                    const baseline = document.querySelector("[data-canary-baseline]");
                    if (baseline) {
                        if (!baseline.disabled) baseline.click();
                        return false;
                    }
                    const button = document.querySelector("[data-canary-portrait]");
                    if (!button || button.disabled) return false;
                    button.click();
                    return true;
                })()
                """;
            var timer = Stopwatch.StartNew();
            while (timer.Elapsed < TimeSpan.FromSeconds(12) && !closing)
            {
                if (await web.ExecuteScriptAsync(open) == "true") break;
                await Task.Delay(50, lifetime.Token);
            }
            const string ready = """
                (() => {
                    const canvas = document.querySelector("[aria-label='WebGL2 portrait illustration']");
                    const generate = [...document.querySelectorAll("button")].find(value => value.textContent === "Generate HD");
                    if (!canvas || canvas.hidden || canvas.width < 128 || canvas.height < 128 || !generate || generate.disabled)
                        return false;
                    const glass = getComputedStyle(document.querySelector(".topbar"));
                    const age = document.getElementById("target-age");
                    const cheek = document.getElementById("tick-cheek");
                    if (location.search || location.hash || localStorage.length || sessionStorage.length || document.cookie ||
                        glass.backdropFilter !== "blur(22px) saturate(1.8)" ||
                        glass.backgroundColor !== "rgba(255, 255, 255, 0.74)" ||
                        !age || age.min !== "144" || age.max !== "1020" ||
                        !cheek || cheek.min !== "-1000" || cheek.max !== "1000" ||
                        document.documentElement.scrollWidth > innerWidth) return false;
                    const wipe = [...document.querySelectorAll("button")].find(value => value.textContent === "Split wipe");
                    if (!wipe) return false;
                    wipe.click();
                    generate.click();
                    return true;
                })()
                """;
            while (timer.Elapsed < TimeSpan.FromSeconds(22) && !closing)
            {
                if (await web.ExecuteScriptAsync(ready) == "true") break;
                await Task.Delay(100, lifetime.Token);
            }
            const string hd = """
                (() => {
                    const result = document.querySelector("[aria-label='Frozen HD comparison']");
                    const source = document.querySelector("[aria-label='Canonical portrait']");
                    if (!result || !source || result.width < 128 || !document.querySelector(".wipe-divider") ||
                        !result.parentElement.textContent.includes("Canonical comparison")) return false;
                    const read = canvas => canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height).data;
                    const actual = read(result), expected = read(source);
                    try { return actual.length === expected.length && actual.every((value, index) => value === expected[index]); }
                    finally { actual.fill(0); expected.fill(0); }
                })()
                """;
            while (timer.Elapsed < TimeSpan.FromSeconds(30) && !closing)
            {
                if (await web.ExecuteScriptAsync(hd) == "true")
                {
                    if (Environment.GetEnvironmentVariable("CHRONOMORPH_NATIVE_LAYOUT") == "1")
                        await AuditModeSwitch(web);
                    if (Environment.GetEnvironmentVariable("CHRONOMORPH_GALLERY_CAPTURE") == "1")
                    {
                        string file = InstalledPayload.Required ? Path.Combine(QualificationOutput(), "chronomorph-gallery-webview2.png") :
                            Path.Combine(root, ".next", "chronomorph-gallery-webview2.png");
                        await using var capture = File.Create(file);
                        await web.CapturePreviewAsync(CoreWebView2CapturePreviewImageFormat.Png, capture);
                    }
                    bool passed = !liveHdCanary || await RunEditedCanary(web);
                    if (passed && !canaryProofLeaked) Environment.ExitCode = 0;
                    break;
                }
                await Task.Delay(100, lifetime.Token);
            }
            if (Environment.ExitCode != 0 && !closing)
                Console.Error.WriteLine(await web.ExecuteScriptAsync("document.querySelector('[role=status]')?.textContent"));
        }
        catch (OperationCanceledException) when (closing) { }
        catch (Exception error) when (canary) { Console.Error.WriteLine("Native WebView2 canary " + error.GetType().Name + " " + error.Message); }
        finally { if (!closing) Close(); }
    }

    private static async Task AuditModeSwitch(CoreWebView2 web)
    {
        using var script = typeof(StudioWindow).Assembly.GetManifestResourceStream("ChronoMorph.ModeSwitchAudit")
            ?? throw new InvalidOperationException("The mode-switch qualification script is missing.");
        using var reader = new StreamReader(script);
        string audit = (await reader.ReadToEndAsync()).Replace("export default ", "", StringComparison.Ordinal);
        try
        {
            foreach (var (width, height) in new[] { (1440, 900), (320, 800) })
            {
                await web.CallDevToolsProtocolMethodAsync("Emulation.setDeviceMetricsOverride",
                    JsonSerializer.Serialize(new { width, height, deviceScaleFactor = 1, mobile = false }));
                string result = await web.ExecuteScriptAsync("(" + audit + ")()");
                using var document = JsonDocument.Parse(result);
                var layout = document.RootElement;
                var viewport = layout.GetProperty("viewport");
                var contrast = layout.GetProperty("contrast");
                Console.Error.WriteLine("Native mode-switch " + result);
                if (viewport[0].GetInt32() != width || viewport[1].GetInt32() != height ||
                    layout.GetProperty("overlap").GetBoolean() || layout.GetProperty("gap").GetDouble() < 8 ||
                    layout.GetProperty("inset").GetDouble() < 8 || contrast.GetArrayLength() != 2 ||
                    contrast[0].GetDouble() < 8.32 || contrast[1].GetDouble() < 12.10 ||
                    layout.GetProperty("options").EnumerateArray().Any(option => option.GetProperty("textClearance").GetDouble() < 8))
                    throw new InvalidOperationException("The native mode switch failed contrast or spacing qualification.");
            }
        }
        finally
        {
            await web.CallDevToolsProtocolMethodAsync("Emulation.clearDeviceMetricsOverride", "{}");
        }
    }

    private async Task<bool> RunEditedCanary(CoreWebView2 web)
    {
        if (Environment.GetEnvironmentVariable("CHRONOMORPH_NATIVE_V2_PAIRS") == "1")
            return await RunPairedCanary(web);
        string? requested = Environment.GetEnvironmentVariable("CHRONOMORPH_NATIVE_SOAK_RUNS");
        if (requested is null) return await EditedCanary(web, 500, 0);
        if (!int.TryParse(requested, out int runs) || runs is < 1 or > 50)
            throw new ArgumentException("The native soak run count must be between 1 and 50.");
        for (int run = 1; run <= runs; run++)
        {
            if (!await EditedCanary(web, run % 2 == 0 ? 500 : 250, run)) return false;
        }
        Console.Error.WriteLine($"Native WebView2 soak accepted {runs} consecutive rendered portraits.");
        return true;
    }

    private const string ConfigureCanaryScenario = """
        const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set;
        const controls = { "target-age": 660, "tick-blur": paired ? 0 : 1000, "tick-wrinkles": paired ? 0 : 500,
            "tick-exposure": paired ? 750 : 0,
            "habit-uv": active ? 1000 : 0, "habit-routine": active ? -1000 : 0 };
        for (const [id, value] of Object.entries(controls)) {
            const input = document.getElementById(id);
            if (!input) return false;
            set.call(input, String(value));
            input.dispatchEvent(new Event("input", { bubbles: true }));
        }
        const group = document.querySelector(".environment-fields").closest("details");
        group.open = true;
        const climate = group.querySelector("select");
        Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, "value").set.call(climate, active ? (paired ? "1" : "4") : "0");
        climate.dispatchEvent(new Event("change", { bubbles: true }));
        return true;
        """;

    private async Task<bool> RunPairedCanary(CoreWebView2 web)
    {
        // One warmup, then three pairs with alternating order. The same worker
        // seed and intrinsic controls are used throughout.
        bool[] scenarios = [false, false, true, true, false, false, true];
        const string revisionScript = """
            /Revision ([0-9]+)/.exec(document.querySelector(".hd-result figcaption")?.textContent ?? "")?.[1] ?? null
            """;
        Console.Error.WriteLine("Native v2 pair fixture subtropical-high-uv 420 660 1000 -1000 exposure=750");
        if (await RunPairedTrial(web, 0, false, revisionScript) is null) return false;
        for (int pair = 1; pair <= 3; pair++)
        {
            bool matched = false;
            int first = pair * 2 - 1;
            for (int attempt = 1; attempt <= 3 && !matched; attempt++)
            {
                Console.Error.WriteLine($"Native v2 pair attempt {pair} {attempt}");
                int? a = await RunPairedTrial(web, first, scenarios[first], revisionScript);
                if (a is null) return false;
                int? b = await RunPairedTrial(web, first + 1, scenarios[first + 1], revisionScript);
                if (b is null) return false;
                matched = Math.Abs(a.Value - b.Value) <= 16;
                Console.Error.WriteLine($"Native v2 pair baseline {pair} {attempt} {a.Value} {b.Value}");
            }
            if (!matched) return false;
        }
        return true;
    }

    private async Task<int?> RunPairedTrial(CoreWebView2 web, int trial, bool scenario, string revisionScript)
    {
        Volatile.Write(ref pairedAdmissionMiB, -1);
        string mode = scenario ? "scenario" : "neutral";
        Console.Error.WriteLine($"Native v2 pair trial {trial} {mode}");
        if (await web.ExecuteScriptAsync("(() => {const paired = true, active = " + (scenario ? "true" : "false") +
            ";" + ConfigureCanaryScenario + "})()") != "true") return null;
        string oldRevision = await web.ExecuteScriptAsync(revisionScript);
        await Task.Delay(1_500, lifetime.Token);
        if (await web.ExecuteScriptAsync("""
            (() => {
                const button = [...document.querySelectorAll("button")].find(b => b.textContent === "Generate HD");
                if (!button || button.disabled) return false;
                button.click();
                return true;
            })()
            """) != "true") return null;
        var timer = Stopwatch.StartNew();
        while (timer.Elapsed < TimeSpan.FromSeconds(160) && !closing)
        {
            string current = await web.ExecuteScriptAsync(revisionScript);
            if (current != "null" && current != oldRevision)
            {
                string caption = await web.ExecuteScriptAsync(
                    "document.querySelector('.hd-result figcaption').textContent");
                Console.Error.WriteLine($"Native v2 pair result {trial} {caption}");
                using var parsed = JsonDocument.Parse(caption);
                if (parsed.RootElement.GetString()?.StartsWith("Generated HD illustration", StringComparison.Ordinal)
                    != true) return null;
                int baseline = Volatile.Read(ref pairedAdmissionMiB);
                return baseline >= 0 ? baseline : null;
            }
            await Task.Delay(200, lifetime.Token);
        }
        return null;
    }

    private async Task<bool> EditedCanary(CoreWebView2 web, int wrinkleTicks, int run)
    {
        bool recordPresentation = Environment.GetEnvironmentVariable("CHRONOMORPH_NATIVE_TRACE") == "1";
        bool trustedPointer = Environment.GetEnvironmentVariable("CHRONOMORPH_NATIVE_TRUSTED_POINTER") == "1";
        bool scenarioWindows = Environment.GetEnvironmentVariable("CHRONOMORPH_NATIVE_V2_WINDOWS") == "1";
        bool maximumBlur = Environment.GetEnvironmentVariable("CHRONOMORPH_NATIVE_MAXIMUM_BLUR") == "1";
        if (trustedPointer && (!recordPresentation || run != 0 ||
            Environment.GetEnvironmentVariable("CHRONOMORPH_NATIVE_PRESENT") != "1"))
            throw new InvalidOperationException("The trusted pointer diagnostic needs one visible traced edited canary.");
        if (scenarioWindows && !trustedPointer)
            throw new InvalidOperationException("The v2 windows require the visible trusted pointer diagnostic.");
        if (Environment.GetEnvironmentVariable("CHRONOMORPH_NATIVE_FLAT") == "1")
        {
            await web.CallDevToolsProtocolMethodAsync("Emulation.setEmulatedMedia", """
                {"features":[{"name":"prefers-reduced-transparency","value":"reduce"}]}
                """);
        }
        var presentationTimer = new Stopwatch();
        bool presentationSaved = false;
        bool presentationInputReady = false;
        bool presentationFinished = !recordPresentation;
        bool idlePassed = true;
        PointerWindow? concurrent = null;
        string edit = $$"""
            (() => {
                const wrinkles = document.getElementById("tick-wrinkles");
                const cheek = document.getElementById("tick-cheek");
                const blur = document.getElementById("tick-blur");
                const caption = document.querySelector(".hd-result figcaption")?.textContent ?? "";
                const revision = /Revision (\d+)/.exec(caption)?.[1];
                if (!wrinkles || !cheek || !blur || !revision) return false;
                window.chronomorphPreviousCanaryRevision = revision;
                const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set;
                set.call(cheek, "0");
                cheek.dispatchEvent(new Event("input", { bubbles: true }));
                set.call(wrinkles, "{{wrinkleTicks}}");
                wrinkles.dispatchEvent(new Event("input", { bubbles: true }));
                if ({{(maximumBlur ? "true" : "false")}}) {
                    set.call(blur, "1000");
                    blur.dispatchEvent(new Event("input", { bubbles: true }));
                }
                return true;
            })()
            """;
        if (await web.ExecuteScriptAsync(edit) != "true") return false;
        if (scenarioWindows)
        {
            if (await web.ExecuteScriptAsync("""
                (() => {
                    const group = document.querySelector('.environment-fields')?.closest('details');
                    const age = document.getElementById('target-age');
                    const climate = group?.querySelector('select');
                    if (!group || !age || !climate) return false;
                    group.open = true;
                    Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value').set.call(climate, '4');
                    climate.dispatchEvent(new Event('change', {bubbles: true}));
                    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(age, '660');
                    age.dispatchEvent(new Event('input', {bubbles: true}));
                    return true;
                })()
                """) != "true") return false;
            await StartPresentationTrace(web);
            var idle = await ReplayTrustedPointer(web, scenario: true);
            try { await SavePresentationTrace(web, run, trustedPointer, "idle", idle); }
            catch (Exception error) when (error is not OperationCanceledException)
            {
                Console.Error.WriteLine("Native idle compositor trace " + error.Message);
                idlePassed = false;
            }
            if (await web.ExecuteScriptAsync("(() => {const paired = false, active = true;" + ConfigureCanaryScenario + "})()") != "true")
                return false;
        }
        const string submit = """
            (() => {
                const caption = document.querySelector(".hd-result figcaption");
                const generate = [...document.querySelectorAll("button")].find(button => button.textContent === "Generate HD");
                if (!caption?.textContent.includes("Earlier edits") || !generate || generate.disabled) return false;
                generate.click();
                return true;
            })()
            """;
        var timer = Stopwatch.StartNew();
        while (await web.ExecuteScriptAsync(submit) != "true")
        {
            if (timer.Elapsed >= TimeSpan.FromSeconds(5)) return false;
            await Task.Delay(50, lifetime.Token);
        }
        Console.Error.WriteLine("Native WebView2 GPU PIDs " + string.Join(',', web.Environment.GetProcessInfos()
            .Where(process => process.Kind == CoreWebView2ProcessKind.Gpu).Select(process => process.ProcessId)));
        await web.ExecuteScriptAsync($$"""
            (() => {
                const cheek = document.getElementById("tick-cheek");
                const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set;
                performance.clearMeasures("studio-frame-work");
                const timing = window.chronomorphCanaryScrub = {
                    start: performance.now(), frame: -1, request: 0, previous: 0, intervals: [], gaps: [], trustedInputs: 0,
                };
                const trustedPointer = {{(trustedPointer ? "true" : "false")}};
                const observeInput = event => { if (event.isTrusted) timing.trustedInputs++; };
                if (trustedPointer) cheek.addEventListener("input", observeInput);
                timing.cleanup = () => cheek.removeEventListener("input", observeInput);
                window.studioFrameProbe = true;
                window.studioSyncProbe = {{(run == 0 && !trustedPointer ? "true" : "false")}};
                const scrub = now => {
                    const frame = Math.floor((now - timing.start) * 60 / 1000);
                    if (frame !== timing.frame) {
                        if (timing.previous) {
                            const interval = now - timing.previous;
                            timing.intervals.push(interval);
                            if (interval > 250) timing.gaps.push({ interval, elapsedMs: now - timing.start,
                                hidden: document.hidden, focused: document.hasFocus() });
                        }
                        timing.previous = now;
                        timing.frame = frame;
                        if (!trustedPointer) {
                            set.call(cheek, String(Math.round(Math.sin((now - timing.start) / 240) * 700)));
                            cheek.dispatchEvent(new Event("input", { bubbles: true }));
                        }
                    }
                    timing.request = requestAnimationFrame(scrub);
                };
                timing.request = requestAnimationFrame(scrub);
            })()
            """);
        const string outcome = """
            (() => {
                const caption = document.querySelector(".hd-result figcaption")?.textContent;
                const revision = /Revision (\d+)/.exec(caption ?? "")?.[1];
                if (!revision || revision === window.chronomorphPreviousCanaryRevision) return null;
                const scrub = window.chronomorphCanaryScrub;
                cancelAnimationFrame(scrub.request);
                scrub.cleanup();
                const timings = performance.getEntriesByName("studio-frame-work").map(sample => sample.duration).sort((a,b) => a-b);
                const intervals = [...scrub.intervals].sort((a,b) => a-b);
                const percentile = (values, p) => values[Math.max(0, Math.ceil(p * values.length) - 1)] ?? 0;
                const peakText = document.querySelector('[title="Last sampled adapter-wide HD peak"]')?.textContent;
                const hd = document.querySelector('[aria-label="Frozen HD comparison"]');
                const pixels = hd.getContext("2d").getImageData(0, 0, hd.width, hd.height).data;
                let minimum = 255, maximum = 0;
                for (let index = 0; index < pixels.length; index += 4) {
                    minimum = Math.min(minimum, pixels[index]);
                    maximum = Math.max(maximum, pixels[index]);
                }
                pixels.fill(0);
                return { caption, peak: Number(peakText?.replace(/[^0-9]/g, "")), frames: timings.length,
                    workP95: percentile(timings, .95), scrubP95: percentile(intervals, .95),
                    scrubP99: percentile(intervals, .99), scrubGaps: scrub.gaps,
                    trustedInputs: scrub.trustedInputs,
                    elapsedMs: Math.round(performance.now() - scrub.start),
                    tonalRange: maximum - minimum,
                    backdrop: getComputedStyle(document.querySelector(".topbar")).backdropFilter };
            })()
            """;
        timer.Restart();
        while (timer.Elapsed < TimeSpan.FromSeconds(160) && !closing)
        {
            if (!presentationFinished && !presentationTimer.IsRunning &&
                await web.ExecuteScriptAsync(scenarioWindows
                    ? "[...document.querySelectorAll('button')].some(b => b.textContent === 'Cancel HD')"
                    : "document.querySelector('.gallery-footer [aria-live]')?.textContent.includes('Generating local detail') === true") == "true")
            {
                try
                {
                    if (trustedPointer)
                    {
                        var priorities = SetPresentationPriorities(web.Environment);
                        foreach (var kind in new[] { CoreWebView2ProcessKind.Browser, CoreWebView2ProcessKind.Renderer, CoreWebView2ProcessKind.Gpu })
                        {
                            if (!priorities.TryGetValue(kind, out var entries) || entries.Count == 0 ||
                                entries.Any(priority => priority != ProcessPriorityClass.High))
                                throw new InvalidOperationException($"WebView2 {kind} did not run at High priority.");
                            Console.Error.WriteLine($"Native WebView2 {kind} priority High ({entries.Count})");
                        }
                    }
                    await StartPresentationTrace(web);
                    presentationTimer.Start();
                    if (trustedPointer) concurrent = await ReplayTrustedPointer(web, scenarioWindows, requireHd: scenarioWindows);
                    presentationInputReady = true;
                }
                catch (Exception error) when (error is not OperationCanceledException)
                {
                    Console.Error.WriteLine("Native compositor input " + error.Message);
                    if (!presentationTimer.IsRunning) presentationFinished = true;
                }
            }
            if (presentationTimer.Elapsed >= TimeSpan.FromSeconds(12) && !presentationFinished)
            {
                presentationFinished = true;
                try
                {
                    await SavePresentationTrace(web, run, trustedPointer, scenarioWindows ? "concurrent-hd" : null, concurrent);
                    presentationSaved = presentationInputReady;
                }
                catch (Exception error) { Console.Error.WriteLine("Native compositor trace " + error.Message); }
            }
            string row = await web.ExecuteScriptAsync(outcome);
            if (row != "null")
            {
                using var result = JsonDocument.Parse(row);
                string caption = result.RootElement.GetProperty("caption").GetString() ?? "";
                int peak = result.RootElement.GetProperty("peak").GetInt32();
                int frames = result.RootElement.GetProperty("frames").GetInt32();
                double workP95 = result.RootElement.GetProperty("workP95").GetDouble();
                double scrubP95 = result.RootElement.GetProperty("scrubP95").GetDouble();
                Console.Error.WriteLine(run == 0 ? "Native WebView2 edited fixture " + row : $"Native WebView2 soak render {run} " + row);
                bool steadyScrub = scrubP95 is > 0 and <= 33.4;
                bool noStalls = run == 0 || result.RootElement.GetProperty("scrubGaps").GetArrayLength() == 0;
                bool visibleDetail = result.RootElement.GetProperty("tonalRange").GetInt32() >= 32;
                bool pointerDelivered = !trustedPointer || (scenarioWindows
                    ? concurrent is not null && concurrent.Trusted >= 3564
                    : result.RootElement.GetProperty("trustedInputs").GetInt32() >= 900);
                bool timingPassed = frames > 0 && workP95 < 16 && steadyScrub && noStalls && pointerDelivered
                    && idlePassed && (!recordPresentation || presentationSaved);
                bool renderPassed = caption.StartsWith("Generated HD illustration", StringComparison.Ordinal)
                    && peak > 0 && peak <= (scenarioWindows ? 11_600 : 12_200) && visibleDetail && !canaryGpuRestarted;
                if (trustedPointer) Console.Error.WriteLine($"Native qualification timing: {(timingPassed ? "PASS" : "FAIL")}");
                if (maximumBlur) Console.Error.WriteLine($"Native qualification max-blur ROCm: {(renderPassed ? "PASS" : "FAIL")}");
                return timingPassed && renderPassed;
            }
            await Task.Delay(150, lifetime.Token);
        }
        return false;
    }

    private sealed record PointerWindow(int Scheduled, int Dispatched, int Trusted, double WorkP95, bool HdActive);

    private static Task<string> StartPresentationTrace(CoreWebView2 web) =>
        web.CallDevToolsProtocolMethodAsync("Tracing.start", """
            {"transferMode":"ReturnAsStream","streamFormat":"json","streamCompression":"gzip","traceConfig":{
              "includedCategories":["benchmark","latencyInfo","blink.user_timing"],
              "traceBufferSizeInKb":131072}}
            """);

    private async Task<PointerWindow?> ReplayTrustedPointer(CoreWebView2 web, bool scenario = false, bool requireHd = false)
    {
        string sliderId = scenario ? "habit-uv" : "tick-cheek";
        using var rect = JsonDocument.Parse(await web.ExecuteScriptAsync($$"""
            (() => {
                const slider = document.getElementById("{{sliderId}}");
                slider.scrollIntoView({ block: "nearest" });
                const box = slider.getBoundingClientRect();
                return { left: box.left, width: box.width, middle: box.top + box.height / 2 };
            })()
            """));
        double left = rect.RootElement.GetProperty("left").GetDouble();
        double width = rect.RootElement.GetProperty("width").GetDouble();
        double y = rect.RootElement.GetProperty("middle").GetDouble();
        if (width < 40) throw new InvalidOperationException("The trusted pointer scrub needs a visible slider.");
        var time = Stopwatch.StartNew();
        Task Send(string type, double x, int buttons, int clickCount) => web.CallDevToolsProtocolMethodAsync(
            "Input.dispatchMouseEvent", JsonSerializer.Serialize(new { type, x, y, button = "left", buttons, clickCount }));
        double point = left + width / 2;
        await Send("mousePressed", point, 1, 1);
        int dispatched = 0;
        try
        {
            // Keep dragging across the measurement boundary, with the same
            // shader, capture and input paths exercised during warm-up.
            await DragFor(TimeSpan.FromSeconds(1));
            await web.CallDevToolsProtocolMethodAsync("Runtime.evaluate", """
                {"expression":"performance.mark('chronomorph-pointer-measurement-start')"}
                """);
            if (scenario)
            {
                await web.ExecuteScriptAsync("""
                    (() => {
                        performance.clearMeasures('studio-frame-work');
                        window.studioFrameProbe = true;
                        window.chronomorphScenarioTrusted = 0;
                        window.chronomorphScenarioListener = event => {
                            if (event.isTrusted) window.chronomorphScenarioTrusted++;
                        };
                        document.getElementById('habit-uv').addEventListener('input', window.chronomorphScenarioListener);
                    })()
                    """);
                var measurement = Stopwatch.StartNew();
                for (int slot = 0; slot < 3600 && !closing; slot++)
                {
                    double due = slot * (1000d / 60);
                    while (measurement.Elapsed.TotalMilliseconds < due)
                        await Task.Delay(1, lifetime.Token);
                    if (measurement.Elapsed.TotalMilliseconds >= due + 1000d / 60) continue;
                    point = left + width * (.17 + .66 * ((slot * 53 % 127) / 126d));
                    await Send("mouseMoved", point, 1, 0);
                    dispatched++;
                }
                while (measurement.Elapsed.TotalSeconds < 60)
                    await Task.Delay(1, lifetime.Token);
                await web.CallDevToolsProtocolMethodAsync("Runtime.evaluate", """
                    {"expression":"performance.mark('chronomorph-pointer-measurement-end')"}
                    """);
            }
            else await DragFor(TimeSpan.FromSeconds(17));

            async Task DragFor(TimeSpan duration)
            {
                TimeSpan end = time.Elapsed + duration;
                while (time.Elapsed < end && !closing)
                {
                    point = left + width * (.5 + .35 * Math.Sin(time.Elapsed.TotalMilliseconds / 260));
                    await Send("mouseMoved", point, 1, 0);
                    await Task.Delay(12, lifetime.Token);
                }
            }
        }
        finally
        {
            await Send("mouseReleased", point, 0, 1);
        }
        // Leave time for display feedback from the last measured input.
        await Task.Delay(50, lifetime.Token);
        if (!scenario) return null;
        using var diagnostics = JsonDocument.Parse(await web.ExecuteScriptAsync("""
            (() => {
                document.getElementById('habit-uv').removeEventListener('input', window.chronomorphScenarioListener);
                const work = performance.getEntriesByName('studio-frame-work').map(sample => sample.duration).sort((a,b) => a-b);
                return { trusted: window.chronomorphScenarioTrusted, workP95: work[Math.ceil(work.length * .95) - 1] ?? 0,
                    hdActive: [...document.querySelectorAll('button')].some(button => button.textContent === 'Cancel HD') };
            })()
            """));
        return new(3600, dispatched, diagnostics.RootElement.GetProperty("trusted").GetInt32(),
            diagnostics.RootElement.GetProperty("workP95").GetDouble(),
            !requireHd || diagnostics.RootElement.GetProperty("hdActive").GetBoolean());
    }

    private async Task SavePresentationTrace(CoreWebView2 web, int run, bool trustedPointer,
        string? scenarioPhase = null, PointerWindow? window = null)
    {
        var receiver = web.GetDevToolsProtocolEventReceiver("Tracing.tracingComplete");
        var completed = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
        void OnComplete(object? _, CoreWebView2DevToolsProtocolEventReceivedEventArgs args) =>
            completed.TrySetResult(args.ParameterObjectAsJson);
        receiver.DevToolsProtocolEventReceived += OnComplete;
        try
        {
            await web.CallDevToolsProtocolMethodAsync("Tracing.end", "{}");
            using var reply = JsonDocument.Parse(await completed.Task.WaitAsync(TimeSpan.FromSeconds(40), lifetime.Token));
            var description = reply.RootElement;
            if (description.GetProperty("dataLossOccurred").GetBoolean())
                throw new InvalidOperationException("The compositor trace lost events.");
            string stream = description.GetProperty("stream").GetString()!;
            string folder = QualificationOutput();
            string tracePath = Path.Combine(folder, scenarioPhase is not null ? $"v2-{scenarioPhase}-compositor.json.gz" :
                trustedPointer ? "native-trusted-compositor.json.gz" : run == 0
                ? "native-compositor-trace.json.gz"
                : $"native-soak-compositor-{run:D2}.json.gz");
            try
            {
                await using var file = File.Create(tracePath);
                long bytes = 0;
                while (bytes < 64L * 1024 * 1024)
                {
                    string request = JsonSerializer.Serialize(new { handle = stream, size = 65_536 });
                    using var chunk = JsonDocument.Parse(await web.CallDevToolsProtocolMethodAsync("IO.read", request));
                    var fragment = chunk.RootElement;
                    string data = fragment.GetProperty("data").GetString()!;
                    byte[] buffer = fragment.TryGetProperty("base64Encoded", out var encoded) && encoded.GetBoolean()
                        ? Convert.FromBase64String(data) : System.Text.Encoding.UTF8.GetBytes(data);
                    bytes += buffer.Length;
                    await file.WriteAsync(buffer, lifetime.Token);
                    if (fragment.GetProperty("eof").GetBoolean())
                    {
                        Console.Error.WriteLine("Native compositor trace bytes " + bytes);
                        Console.Error.WriteLine("Native compositor trace path " + tracePath);
                        break;
                    }
                }
                if (bytes >= 64L * 1024 * 1024) throw new InvalidOperationException("The compositor trace exceeded its output limit.");
            }
            finally { await web.CallDevToolsProtocolMethodAsync("IO.close", JsonSerializer.Serialize(new { handle = stream })); }
            await using var source = File.OpenRead(tracePath);
            await using var gzip = new System.IO.Compression.GZipStream(source, System.IO.Compression.CompressionMode.Decompress);
            using var contents = await JsonDocument.ParseAsync(gzip, cancellationToken: lifetime.Token);
            if (!contents.RootElement.GetProperty("traceEvents").EnumerateArray().Any(entry =>
                entry.GetProperty("name").GetString() is "PipelineReporter" or "SubmitCompositorFrameToPresentationCompositorFrame"))
                throw new InvalidOperationException("The compositor trace contained no frame timing events.");
            if (scenarioPhase is not null && window is null)
                throw new InvalidOperationException("The v2 measurement window did not finish.");
            if (trustedPointer) CheckTrustedPointerTrace(contents.RootElement.GetProperty("traceEvents"), scenarioPhase, window);
        }
        finally { receiver.DevToolsProtocolEventReceived -= OnComplete; }
    }

    private string QualificationOutput()
    {
        string folder = InstalledPayload.Required
            ? Path.Combine(Path.GetTempPath(), "ChronoMorph-qualification-" + Guid.NewGuid().ToString("N"))
            : Path.Combine(root, ".runtime", "qualification");
        Directory.CreateDirectory(folder);
        return folder;
    }

    private void CheckTrustedPointerTrace(JsonElement events, string? scenarioPhase, PointerWindow? window)
    {
        long boundary = events.EnumerateArray().Single(entry =>
            entry.GetProperty("name").GetString() == "chronomorph-pointer-measurement-start").GetProperty("ts").GetInt64();
        long end = window is null ? long.MaxValue : events.EnumerateArray().Single(entry =>
            entry.GetProperty("name").GetString() == "chronomorph-pointer-measurement-end").GetProperty("ts").GetInt64();
        var started = new Dictionary<(int Process, int Thread, string Id), long>();
        var durations = new List<double>();
        var warmup = new List<double>();
        int negativeDisplayIds = 0;
        foreach (var entry in events.EnumerateArray())
        {
            if (entry.GetProperty("name").GetString() != "EventLatency" ||
                !entry.TryGetProperty("id2", out var id)) continue;
            var key = (entry.GetProperty("pid").GetInt32(), entry.GetProperty("tid").GetInt32(), id.GetRawText());
            long timestamp = entry.GetProperty("ts").GetInt64();
            switch (entry.GetProperty("ph").GetString())
            {
                case "b" when entry.GetProperty("args").TryGetProperty("event_latency", out var latency) &&
                    latency.TryGetProperty("event_type", out var type) &&
                    (type.GetString() == "MOUSE_DRAGGED" || window is null && type.GetString() == "MOUSE_MOVED_EVENT") &&
                    latency.TryGetProperty("display_trace_id", out var display):
                    if (display.TryGetInt64(out long signedId))
                    {
                        if (signedId == 0) break;
                        if (signedId < 0 && timestamp >= boundary) negativeDisplayIds++;
                    }
                    else if (display.GetUInt64() == 0) break;
                    started.Add(key, timestamp);
                    break;
                case "e" when started.Remove(key, out long beginning):
                    if (beginning < end) (beginning < boundary ? warmup : durations).Add((timestamp - beginning) / 1000d);
                    break;
            }
        }
        if (window is not null)
        {
            durations.Sort();
            double Quantile(double p) => durations.Count == 0 ? double.PositiveInfinity : durations[(int)Math.Ceiling(p * durations.Count) - 1];
            double p95WithDrops = durations.Count < Math.Ceiling(.95 * window.Scheduled)
                ? double.PositiveInfinity : durations[(int)Math.Ceiling(.95 * window.Scheduled) - 1];
            int paired = Math.Min(durations.Count, Math.Min(window.Dispatched, window.Trusted));
            uint? refresh = DisplayRefresh.ForScreen(Screen.FromControl(this));
            Console.Error.WriteLine("Native v2 scenario presentation " + JsonSerializer.Serialize(new
            {
                phase = scenarioPhase, refresh, window.Scheduled, window.Dispatched, window.Trusted, paired,
                dropped = window.Scheduled - window.Dispatched, unpaired = window.Scheduled - paired,
                presented = durations.Count, pending = started.Values.Count(ts => ts >= boundary && ts < end),
                p95Ms = double.IsFinite(p95WithDrops) ? p95WithDrops : (double?)null,
                p99Ms = durations.Count > 0 ? Quantile(.99) : (double?)null, appWorkP95Ms = window.WorkP95, window.HdActive
            }));
            if (refresh is null or < 60 || paired < Math.Ceiling(.99 * window.Scheduled) ||
                p95WithDrops > 16 || !(window.WorkP95 is > 0 and < 16) || !window.HdActive ||
                durations.Count == 0 || durations[0] < 0)
                throw new InvalidOperationException("The v2 presentation window missed its pairing, timing or concurrency gate.");
            return;
        }
        if (durations.Count < 900 || warmup.Count == 0 || started.Count != 0 ||
            durations.Min() < 0 || warmup.Min() < 0)
            throw new InvalidOperationException("The trusted pointer trace lacked complete presentation intervals.");
        durations.Sort();
        double Percentile(double probability) => durations[(int)Math.Ceiling(probability * durations.Count) - 1];
        double p95 = Percentile(.95);
        int over33_4 = durations.Count(value => value > 33.4);
        Console.Error.WriteLine("Native trusted pointer presentation " + JsonSerializer.Serialize(new
        {
            samples = durations.Count, p95Ms = p95, p99Ms = Percentile(.99),
            maximumMs = durations[^1], over33_4, negativeDisplayIds,
            warmupSamples = warmup.Count, warmupMaximumMs = warmup.Max(),
        }));
        if (p95 > 16 || over33_4 != 0)
            throw new InvalidOperationException("The trusted pointer trace exceeded its presentation limits.");
    }

    private void Stop(object? sender, FormClosingEventArgs args)
    {
        if (closing) return;
        if (liveHdCanary) Console.Error.WriteLine("Native WebView2 closing " + args.CloseReason);
        closing = true;
        lifetime.Cancel();
        bootstrap = null;
        view.Dispose();
        if (server is not null)
        {
            try
            {
                server.StandardInput.Close();
                if (!server.WaitForExit(1800))
                {
                    server.Kill(entireProcessTree: true);
                    server.WaitForExit(1000);
                }
            }
            catch (InvalidOperationException) { }
            finally { server.Dispose(); }
        }
        if (canaryProofLeaked)
        {
            Console.Error.WriteLine("The native host exposed a bootstrap proof in diagnostics.");
            Environment.ExitCode = 1;
        }
        canaryProofs = null;
        decoderSandbox?.Dispose();
        decoderSandbox = null;
        hdSandbox?.Dispose();
        hdSandbox = null;
        try { if (Directory.Exists(profile)) Directory.Delete(profile, recursive: true); }
        catch (IOException) { }
        catch (UnauthorizedAccessException) { }
    }

    [GeneratedRegex("^http://127\\.0\\.0\\.1:[1-9][0-9]{0,4}$", RegexOptions.CultureInvariant)]
    private static partial Regex LoopbackOrigin();

    [GeneratedRegex("^[A-Za-z0-9_-]{43}$", RegexOptions.CultureInvariant)]
    private static partial Regex Proof();
}
