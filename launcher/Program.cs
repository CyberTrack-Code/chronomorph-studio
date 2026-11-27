using System.Diagnostics;
using System.Text.Json;
using System.Text.RegularExpressions;
using Microsoft.Web.WebView2.Core;
using Microsoft.Web.WebView2.WinForms;

namespace ChronoMorph;

internal static class Program
{
    [STAThread]
    private static void Main(string[] args)
    {
        if (args.Length == 1 && args[0] == "rgb1024")
        {
            Environment.ExitCode = MediaChild.Run(args[0]).GetAwaiter().GetResult();
            return;
        }
        bool canary = args.SequenceEqual(new[] { "--canary" });
        if (args.Length > 0 && !canary) { Environment.ExitCode = 2; return; }
        if (canary) Environment.ExitCode = 1;
        ApplicationConfiguration.Initialize();
        Application.Run(new StudioWindow(canary));
    }
}

internal sealed partial class StudioWindow : Form
{
    private readonly WebView2 view = new() { Dock = DockStyle.Fill, Visible = false };
    private readonly string root = Path.GetFullPath(Directory.GetCurrentDirectory());
    private readonly string profile = Path.Combine(Path.GetTempPath(), "ChronoMorph-" + Guid.NewGuid().ToString("N"));
    private readonly CancellationTokenSource lifetime = new();
    private readonly bool canary;
    private Process? server;
    private DecoderSandbox? decoderSandbox;
    private Uri? page;
    private string? bootstrap;
    private ulong navigation;
    private bool delivered;
    private bool closing;

    public StudioWindow(bool canary)
    {
        this.canary = canary;
        Text = "ChronoMorph Studio";
        Width = 1450;
        Height = 920;
        MinimumSize = new Size(680, 520);
        Controls.Add(view);
        if (canary) Load += Open;
        else Shown += Open;
        FormClosing += Stop;
    }

    private async void Open(object? sender, EventArgs args)
    {
        try
        {
            string runtime = Path.GetFullPath(Environment.GetEnvironmentVariable("CHRONOMORPH_WEBVIEW_RUNTIME")
                ?? RuntimeFolder());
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
            Configure(environment);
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

    private string RuntimeFolder()
    {
        string bundled = Path.Combine(root, ".runtime", "webview2");
        if (File.Exists(Path.Combine(bundled, "msedgewebview2.exe"))) return bundled;
        return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFilesX86),
            "Microsoft", "EdgeWebView", "Application", "158.0.4370.45");
    }

    private async Task StartServer(CancellationToken cancellation)
    {
        string node = Path.GetFullPath(Environment.GetEnvironmentVariable("CHRONOMORPH_NODE")
            ?? Environment.GetEnvironmentVariable("npm_node_execpath")
            ?? Path.Combine(root, ".runtime", "node", "node.exe"));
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
        if (canary) info.Environment["CHRONOMORPH_MEDIA_DIAGNOSTICS"] = "1";
        server = Process.Start(info) ?? throw new InvalidOperationException("The private server could not start.");
        server.ErrorDataReceived += (_, args) => { if (canary && args.Data is string line) Console.Error.WriteLine(line); };
        server.BeginErrorReadLine();
        using var deadline = CancellationTokenSource.CreateLinkedTokenSource(cancellation);
        deadline.CancelAfter(TimeSpan.FromSeconds(10));
        string message = await server.StandardOutput.ReadLineAsync(deadline.Token)
            ?? throw new InvalidOperationException("The private server could not open its bootstrap pipe.");
        using var decoded = JsonDocument.Parse(message);
        var body = decoded.RootElement;
        string? origin = body.GetProperty("origin").GetString();
        if (origin is null || !LoopbackOrigin().IsMatch(origin) ||
            !Uri.TryCreate(origin, UriKind.Absolute, out page) || page.Port is < 1 or > 65535 ||
            !Proof().IsMatch(body.GetProperty("bearer").GetString() ?? "") ||
            !Proof().IsMatch(body.GetProperty("csrf").GetString() ?? ""))
            throw new InvalidOperationException("The private server supplied an invalid bootstrap record.");
        bootstrap = message;
    }

    private void Configure(CoreWebView2Environment environment)
    {
        CoreWebView2 web = view.CoreWebView2;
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
        web.ProcessFailed += (_, _) => Close();
        view.Visible = true;
        web.Navigate(page!.AbsoluteUri);
    }

    private async Task SyntheticCanary(CoreWebView2 web)
    {
        try
        {
            const string open = """
                (() => {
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
                    if (!result || !source || result.width < 128 ||
                        !result.parentElement.textContent.includes("Canonical comparison")) return false;
                    const read = canvas => canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height).data;
                    const actual = read(result), expected = read(source);
                    try { return actual.length === expected.length && actual.every((value, index) => value === expected[index]); }
                    finally { actual.fill(0); expected.fill(0); }
                })()
                """;
            while (timer.Elapsed < TimeSpan.FromSeconds(30) && !closing)
            {
                if (await web.ExecuteScriptAsync(hd) == "true") { Environment.ExitCode = 0; break; }
                await Task.Delay(100, lifetime.Token);
            }
            if (Environment.ExitCode != 0 && !closing)
                Console.Error.WriteLine(await web.ExecuteScriptAsync("document.querySelector('[role=status]')?.textContent"));
        }
        catch (OperationCanceledException) when (closing) { }
        finally { if (!closing) Close(); }
    }

    private void Stop(object? sender, FormClosingEventArgs args)
    {
        if (closing) return;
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
        decoderSandbox?.Dispose();
        decoderSandbox = null;
        try { if (Directory.Exists(profile)) Directory.Delete(profile, recursive: true); }
        catch (IOException) { }
        catch (UnauthorizedAccessException) { }
    }

    [GeneratedRegex("^http://127\\.0\\.0\\.1:[1-9][0-9]{0,4}$", RegexOptions.CultureInvariant)]
    private static partial Regex LoopbackOrigin();

    [GeneratedRegex("^[A-Za-z0-9_-]{43}$", RegexOptions.CultureInvariant)]
    private static partial Regex Proof();
}
