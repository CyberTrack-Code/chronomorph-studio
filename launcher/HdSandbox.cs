using System.Diagnostics;
using System.Globalization;
using System.Net;
using System.Net.Sockets;
using System.Runtime.InteropServices;
using System.Security.AccessControl;
using System.Security.Principal;

namespace ChronoMorph;

internal sealed class HdSandbox : IDisposable
{
    private const int MaxRenderInput = 7 * 1024 * 1024 + 68 + 1024;
    private readonly DirectoryInfo root;
    private readonly FileSystemAccessRule readOnly;
    private readonly string cache;
    private readonly string profile = "ChronoMorphGPU" + Guid.NewGuid().ToString("N");
    internal string Profile => profile;
    internal string Cache => cache;
    internal string Root => root.FullName;

    internal HdSandbox(string offlineRoot)
    {
        root = new DirectoryInfo(offlineRoot);
        if (!File.Exists(Path.Combine(root.FullName, "python", "python.exe")) ||
            !File.Exists(Path.Combine(root.FullName, "renderer", "hd_worker.py")))
            throw new InvalidOperationException("The staged offline GPU runtime is missing.");
        for (DirectoryInfo? directory = root; directory is not null; directory = directory.Parent)
        {
            if ((directory.Attributes & FileAttributes.ReparsePoint) != 0)
                throw new InvalidOperationException("The staged GPU runtime must use regular ancestor directories.");
        }
        Marshal.ThrowExceptionForHR(DecoderSandbox.CreateAppContainerProfile(
            profile, "ChronoMorph GPU worker", "Offline local diffusion", 0, 0, out nint nativeSid));
        try
        {
            var sid = new SecurityIdentifier(nativeSid);
            Marshal.ThrowExceptionForHR(GetAppContainerFolderPath(sid.Value, out nint folder));
            try { cache = Marshal.PtrToStringUni(folder) ?? throw new InvalidOperationException("No GPU AppContainer data directory."); }
            finally { Marshal.FreeCoTaskMem(folder); }
            Directory.CreateDirectory(Path.Combine(cache, "Temp"));
            Directory.CreateDirectory(Path.Combine(cache, "comgr"));
            readOnly = Access(sid, FileSystemRights.ReadAndExecute);
            SetAccess(root, readOnly, add: true);
        }
        catch
        {
            Dispose();
            throw;
        }
        finally { DecoderSandbox.FreeSid(nativeSid); }
    }

    private static FileSystemAccessRule Access(SecurityIdentifier sid, FileSystemRights rights) =>
        new(sid, rights, InheritanceFlags.ContainerInherit | InheritanceFlags.ObjectInherit,
            PropagationFlags.None, AccessControlType.Allow);

    private static void SetAccess(DirectoryInfo directory, FileSystemAccessRule rule, bool add)
    {
        DirectorySecurity access = directory.GetAccessControl();
        if (add) access.AddAccessRule(rule);
        else access.RemoveAccessRuleSpecific(rule);
        directory.SetAccessControl(access);
    }

    public void Dispose()
    {
        try
        {
            if (readOnly is not null) SetAccess(root, readOnly, add: false);
        }
        finally { DecoderSandbox.DeleteAppContainerProfile(profile); }
    }

    [DllImport("userenv.dll", CharSet = CharSet.Unicode, ExactSpelling = true)]
    private static extern int GetAppContainerFolderPath(string sid, out nint folder);

    private static (Process Process, Stream Input, Stream Output, Stream Error) Start(
        string root, string profile, string cache, string mode, string value, nint job, string? probeOrdinal = null)
    {
        string windows = Environment.GetFolderPath(Environment.SpecialFolder.Windows);
        string localData = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        string userProfile = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        string temporary = Path.GetTempPath();
        string packages = Path.Combine(root, "python", "Lib", "site-packages");
        var environment = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
        {
            ["SystemRoot"] = windows, ["WINDIR"] = windows,
            ["PATH"] = Path.Combine(root, "python") + ";" + Path.Combine(windows, "System32"),
            // The process broker expects desktop paths as inputs to its own
            // AppContainer redirection. The worker applies its exact cache path after launch.
            ["LOCALAPPDATA"] = localData, ["USERPROFILE"] = userProfile,
            ["TEMP"] = temporary, ["TMP"] = temporary,
            ["CHRONOMORPH_APP_CACHE"] = cache,
            // The restricted token can open the staged archives by absolute
            // path even when HIP cannot resolve them relative to a loaded DLL.
            ["ROCM_KPACK_PATH_PREFIX"] = string.Join(';',
                Path.Combine(packages, "torch", ".kpack", "torch_gfx1201.kpack"),
                Path.Combine(packages, "torchvision", ".kpack", "torchvision_gfx1201.kpack")),
            ["PYTHONDONTWRITEBYTECODE"] = "1",
        };
        if (mode == "--pipe") environment["HIP_VISIBLE_DEVICES"] = value;
        else if (probeOrdinal is not null)
        {
            environment["HIP_VISIBLE_DEVICES"] = probeOrdinal;
            environment["AMD_LOG_LEVEL"] = "2";
        }
        string[] arguments = mode == "--pipe"
            ? ["-E", "-s", "-B", "-u", "-X", "faulthandler", "-m", "renderer.hd_worker", mode]
            : ["-E", "-s", "-B", "-u", "-X", "faulthandler", "-m", "renderer.hd_worker", mode, value];
        string interpreter = Path.Combine(root, "python");
        // MediaPipe probes the working directory's parent for runfiles. Keep
        // that lookup inside the AppContainer's read-only installation.
        return DecoderSandbox.StartRestricted(root, profile, Path.Combine(interpreter, "python.exe"), arguments, job,
            environment, workingDirectory: interpreter, belowNormalPriority: mode == "--pipe");
    }

    internal static async Task<int> RunCanary(string repository, string ordinal)
    {
        if (!Environment.Is64BitProcess) throw new InvalidOperationException("The GPU worker requires an x64 launcher.");
        using var sandbox = new HdSandbox(Path.Combine(repository, ".runtime", "hd-offline"));
        using var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        int boundPort = ((IPEndPoint)listener.LocalEndpoint).Port;
        using (var control = new TcpClient())
        {
            await control.ConnectAsync(IPAddress.Loopback, boundPort);
            using var accepted = await listener.AcceptTcpClientAsync();
        }
        string port = boundPort.ToString(CultureInfo.InvariantCulture);
        nint job = MediaChild.BoundedJob(TimeSpan.FromMinutes(2), unchecked((nuint)(8UL * 1024 * 1024 * 1024)));
        if (job == 0) throw new InvalidOperationException("Could not set the GPU probe Job Object limits.");
        try
        {
            var child = Start(sandbox.Root, sandbox.Profile, sandbox.Cache, "--sandbox-check", port, job, ordinal);
            using var process = child.Process;
            using Stream childInput = child.Input, childOutput = child.Output, childError = child.Error;
            using var deadline = new CancellationTokenSource(TimeSpan.FromSeconds(90));
            try
            {
                await Task.WhenAll(
                    MediaChild.Relay(childOutput, Console.OpenStandardOutput(), 4096, deadline.Token, closeWriter: false),
                    MediaChild.Relay(childError, Console.OpenStandardError(), 32 * 1024, deadline.Token, closeWriter: false),
                    process.WaitForExitAsync(deadline.Token)).WaitAsync(deadline.Token);
                if (process.ExitCode == 0) Console.WriteLine("GPU canary ran under a capability-free token in a one-process bounded Job Object.");
                return process.ExitCode;
            }
            finally
            {
                if (!process.HasExited)
                {
                    try { process.Kill(); }
                    catch (InvalidOperationException) when (process.HasExited) { }
                    await process.WaitForExitAsync().WaitAsync(TimeSpan.FromSeconds(4));
                }
            }
        }
        finally { MediaChild.ReleaseJob(job); }
    }

    internal static async Task<int> RunRender(string repository)
    {
        string root = Path.GetFullPath(Path.Combine(repository, ".runtime", "hd-offline"));
        string? profile = Environment.GetEnvironmentVariable("CHRONOMORPH_HD_PROFILE");
        string? cache = Environment.GetEnvironmentVariable("CHRONOMORPH_HD_CACHE");
        string? ordinal = Environment.GetEnvironmentVariable("HIP_VISIBLE_DEVICES");
        if (!Environment.Is64BitProcess || profile is null || !profile.StartsWith("ChronoMorphGPU", StringComparison.Ordinal)
            || cache is null || !Path.IsPathFullyQualified(cache)
            || !int.TryParse(ordinal, NumberStyles.None, CultureInfo.InvariantCulture, out int device) || device is < 0 or > 31)
            throw new InvalidOperationException("The native GPU bootstrap environment is invalid.");
        nint job = MediaChild.BoundedJob(TimeSpan.FromMinutes(15), unchecked((nuint)(16UL * 1024 * 1024 * 1024)));
        if (job == 0) throw new InvalidOperationException("Could not set the GPU render Job Object limits.");
        try
        {
            var child = Start(root, profile, cache, "--pipe", ordinal!, job);
            using var process = child.Process;
            using Stream childInput = child.Input, childOutput = child.Output, childError = child.Error;
            if (process.PriorityClass != ProcessPriorityClass.BelowNormal)
                throw new InvalidOperationException("The restricted render worker did not run at BelowNormal priority.");
            Console.Error.WriteLine("trace restricted_worker_priority=BelowNormal");
            using var deadline = new CancellationTokenSource(TimeSpan.FromSeconds(150));
            var input = MediaChild.Relay(Console.OpenStandardInput(), childInput, MaxRenderInput,
                deadline.Token, closeWriter: true);
            var completion = Task.WhenAll(
                MediaChild.Relay(childOutput, Console.OpenStandardOutput(), 3 * 1024 * 1024 + 1, deadline.Token, closeWriter: false),
                MediaChild.Relay(childError, Console.OpenStandardError(), 256 * 1024, deadline.Token, closeWriter: false),
                process.WaitForExitAsync(deadline.Token));
            try
            {
                if (await Task.WhenAny(input, completion).WaitAsync(deadline.Token) == input)
                {
                    await input;
                    if (!process.HasExited) process.Kill();
                }
                await completion.WaitAsync(deadline.Token);
                Console.Error.WriteLine("trace restricted_process_exit=0x" + process.ExitCode.ToString("X8", CultureInfo.InvariantCulture)
                    + " peak_committed_bytes=" + MediaChild.PeakProcessMemory(job).ToString(CultureInfo.InvariantCulture));
                return process.ExitCode;
            }
            finally
            {
                if (!process.HasExited)
                {
                    try { process.Kill(); }
                    catch (InvalidOperationException) when (process.HasExited) { }
                    await process.WaitForExitAsync().WaitAsync(TimeSpan.FromSeconds(4));
                }
            }
        }
        finally
        {
            MediaChild.ReleaseJob(job);
            Console.Error.WriteLine("trace restricted_job_released");
        }
    }
}
