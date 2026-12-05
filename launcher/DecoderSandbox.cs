using System.ComponentModel;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Runtime.CompilerServices;
using System.Security.AccessControl;
using System.Security.Principal;
using System.Text;
using Microsoft.Win32.SafeHandles;

namespace ChronoMorph;

internal sealed class DecoderSandbox : IDisposable
{
    private const uint CreateSuspended = 0x00000004;
    private const uint BelowNormalPriorityClass = 0x00004000;
    private const uint CreateUnicodeEnvironment = 0x00000400;
    private const uint ExtendedStartupInfoPresent = 0x00080000;
    private const uint CreateNoWindow = 0x08000000;

    private readonly string name = "ChronoMorphDecoder" + Guid.NewGuid().ToString("N");
    internal string Root { get; } = Path.Combine(Path.GetTempPath(), "ChronoMorphDecoder-" + Guid.NewGuid().ToString("N"));
    internal string Profile => name;

    internal DecoderSandbox(string repository, string node)
    {
        int created = CreateAppContainerProfile(name, "ChronoMorph decoder", "Offline image decoder", 0, 0, out nint sid);
        if (created < 0) throw new Win32Exception(created, "Could not create the decoder AppContainer. HRESULT 0x" + created.ToString("X8"));
        try
        {
            var directory = Directory.CreateDirectory(Root);
            DirectorySecurity access = directory.GetAccessControl();
            access.AddAccessRule(new FileSystemAccessRule(new SecurityIdentifier(sid), FileSystemRights.ReadAndExecute,
                InheritanceFlags.ContainerInherit | InheritanceFlags.ObjectInherit, PropagationFlags.None, AccessControlType.Allow));
            directory.SetAccessControl(access);
            Copy(node, Path.Combine(Root, "node.exe"));
            foreach (string file in new[] { "decode.mjs", "preview-matrix.mjs" })
                Copy(Path.Combine(repository, "scripts", file), Path.Combine(Root, "scripts", file));
            foreach (string dependency in new[] { "sharp", "detect-libc", "semver", "@img/colour", "@img/sharp-win32-x64" })
            {
                string origin = Path.Combine(repository, "node_modules", dependency);
                string target = Path.Combine(Root, "node_modules", dependency);
                foreach (string file in Directory.EnumerateFiles(origin, "*", SearchOption.AllDirectories))
                    Copy(file, Path.Combine(target, Path.GetRelativePath(origin, file)));
            }
        }
        catch { Dispose(); throw; }
        finally { FreeSid(sid); }
    }

    private static void Copy(string input, string output)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(output)!);
        using var existing = File.OpenRead(input);
        using var copy = new FileStream(output, FileMode.CreateNew, FileAccess.Write, FileShare.None);
        existing.CopyTo(copy);
    }

    public void Dispose()
    {
        DeleteAppContainerProfile(name);
        try { if (Directory.Exists(Root)) Directory.Delete(Root, recursive: true); }
        catch (IOException) { }
        catch (UnauthorizedAccessException) { }
    }

    internal static (Process Process, Stream Input, Stream Output, Stream Error) Start(string root, string profile, string operation, nint job)
    {
        if (!profile.StartsWith("ChronoMorphDecoder", StringComparison.Ordinal))
            throw new InvalidOperationException("Invalid decoder profile.");
        string exe = Path.Combine(root, "node.exe");
        string scripts = Path.Combine(root, "scripts");
        string modules = Path.Combine(root, "node_modules");
        return StartRestricted(root, profile, exe, new[]
        {
            "--permission", "--allow-addons", "--max-old-space-size=96", "--preserve-symlinks",
            "--preserve-symlinks-main", "--allow-fs-read=" + scripts, "--allow-fs-read=" + modules,
            Path.Combine(scripts, "decode.mjs"), operation,
        }, job);
    }

    internal static (Process Process, Stream Input, Stream Output, Stream Error) StartRestricted(
        string root, string profile, string exe, IReadOnlyList<string> arguments, nint job,
        IReadOnlyDictionary<string, string>? environment = null, string? workingDirectory = null,
        bool belowNormalPriority = false)
    {
        Marshal.ThrowExceptionForHR(DeriveAppContainerSidFromAppContainerName(profile, out nint sid));
        nint list = 0, capabilities = 0, handles = 0, environmentBlock = 0;
        bool initialized = false;
        try
        {
            var security = new SecurityAttributes { Size = Marshal.SizeOf<SecurityAttributes>(), Inherit = true };
            Check(CreatePipe(out var childInput, out var parentInput, ref security, 0));
            using (childInput)
            {
                Check(CreatePipe(out var parentOutput, out var childOutput, ref security, 0));
                Check(CreatePipe(out var parentError, out var childError, ref security, 0));
                using (childOutput)
                using (childError)
                {
                    try
                    {
                        Check(SetHandleInformation(parentInput, 1, 0));
                        Check(SetHandleInformation(parentOutput, 1, 0));
                        Check(SetHandleInformation(parentError, 1, 0));
                        nuint bytes = 0;
                        InitializeProcThreadAttributeList(0, 2, 0, ref bytes);
                        if (bytes == 0) throw new Win32Exception();
                        list = Marshal.AllocHGlobal((nint)bytes);
                        Check(InitializeProcThreadAttributeList(list, 2, 0, ref bytes));
                        initialized = true;
                        var lowbox = new SecurityCapabilities { Sid = sid };
                        capabilities = Marshal.AllocHGlobal(Marshal.SizeOf<SecurityCapabilities>());
                        Marshal.StructureToPtr(lowbox, capabilities, false);
                        Check(UpdateProcThreadAttribute(list, 0, 0x00020009, capabilities, (nuint)Marshal.SizeOf<SecurityCapabilities>(), 0, 0));
                        handles = Marshal.AllocHGlobal(IntPtr.Size * 3);
                        Marshal.WriteIntPtr(handles, 0, childInput.DangerousGetHandle());
                        Marshal.WriteIntPtr(handles, IntPtr.Size, childOutput.DangerousGetHandle());
                        Marshal.WriteIntPtr(handles, IntPtr.Size * 2, childError.DangerousGetHandle());
                        Check(UpdateProcThreadAttribute(list, 0, 0x00020002, handles, (nuint)(IntPtr.Size * 3), 0, 0));
                        var startup = new StartupEx
                        {
                            Info = new Startup
                            {
                                Size = Marshal.SizeOf<StartupEx>(), Flags = 0x100,
                                StdInput = childInput.DangerousGetHandle(), StdOutput = childOutput.DangerousGetHandle(),
                                StdError = childError.DangerousGetHandle(),
                            },
                            AttributeList = list,
                        };
                        string Quote(string text) => "\"" + text + "\"";
                        var command = new StringBuilder(string.Join(" ", arguments.Prepend(exe).Select(Quote)));
                        if (environment is not null)
                        {
                            string entries = string.Join('\0', environment.OrderBy(pair => pair.Key, StringComparer.OrdinalIgnoreCase)
                                .Select(pair => pair.Key + "=" + pair.Value));
                            environmentBlock = Marshal.StringToHGlobalUni(entries + '\0');
                        }
                        uint flags = CreateSuspended | CreateUnicodeEnvironment | ExtendedStartupInfoPresent | CreateNoWindow;
                        if (belowNormalPriority) flags |= BelowNormalPriorityClass;
                        Check(CreateProcessW(exe, command, 0, 0, true, flags, environmentBlock,
                            workingDirectory ?? root, ref startup, out var child));
                        try
                        {
                            Check(AssignProcessToJobObject(job, child.Handle));
                            Check(IsProcessInJob(child.Handle, job, out bool inJob));
                            if (!inJob) throw new InvalidOperationException("The child was not assigned to its bounded Job Object.");
                            VerifyToken(child.Handle);
                            Check(ResumeThread(child.Thread) != uint.MaxValue);
                            var process = Process.GetProcessById(child.Id);
                            return (process, new FileStream(parentInput, FileAccess.Write), new FileStream(parentOutput, FileAccess.Read),
                                new FileStream(parentError, FileAccess.Read));
                        }
                        catch { TerminateProcess(child.Handle, 2); throw; }
                        finally { CloseHandle(child.Thread); CloseHandle(child.Handle); }
                    }
                    catch
                    {
                        parentInput.Dispose();
                        parentOutput.Dispose();
                        parentError.Dispose();
                        throw;
                    }
                }
            }
        }
        finally
        {
            if (initialized) DeleteProcThreadAttributeList(list);
            Marshal.FreeHGlobal(list);
            Marshal.FreeHGlobal(capabilities);
            Marshal.FreeHGlobal(handles);
            Marshal.FreeHGlobal(environmentBlock);
            FreeSid(sid);
        }
    }

    private static void Check(bool succeeded, [CallerArgumentExpression("succeeded")] string? operation = null)
    {
        if (!succeeded)
        {
            int code = Marshal.GetLastWin32Error();
            throw new Win32Exception(code, (operation?.Split('(')[0] ?? "Win32 operation") + " failed (" + code + ").");
        }
    }

    private static void VerifyToken(nint process)
    {
        Check(OpenProcessToken(process, 8, out var token));
        using (token)
        {
            Check(GetTokenInformation(token, 29, out uint appContainer, sizeof(uint), out _));
            if (appContainer != 1) throw new InvalidOperationException("The child did not receive an AppContainer token.");
            nint buffer = Marshal.AllocHGlobal(4096);
            try
            {
                Check(GetTokenGroups(token, 30, buffer, 4096, out uint size));
                if (size < sizeof(uint) || Marshal.ReadInt32(buffer) != 0)
                    throw new InvalidOperationException("The child token has unexpected capabilities.");
            }
            finally { Marshal.FreeHGlobal(buffer); }
        }
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct SecurityAttributes
    {
        public int Size;
        public nint Descriptor;
        [MarshalAs(UnmanagedType.Bool)] public bool Inherit;
    }
    [StructLayout(LayoutKind.Sequential)]
    private struct SecurityCapabilities
    {
        public nint Sid, Capabilities;
        public uint Count, Reserved;
    }
    [StructLayout(LayoutKind.Sequential)]
    private struct Startup
    {
        public int Size;
        public nint Reserved, Desktop, Title;
        public uint X, Y, Width, Height, Columns, Rows, Fill, Flags;
        public ushort Show, ReservedBytes;
        public nint ReservedBuffer, StdInput, StdOutput, StdError;
    }
    [StructLayout(LayoutKind.Sequential)]
    private struct StartupEx
    {
        public Startup Info;
        public nint AttributeList;
    }
    [StructLayout(LayoutKind.Sequential)]
    private struct ProcessInfo
    {
        public nint Handle, Thread;
        public int Id, ThreadId;
    }
    [DllImport("userenv.dll", CharSet = CharSet.Unicode, ExactSpelling = true)]
    internal static extern int CreateAppContainerProfile(string name, string displayName, string? description, nint caps, uint count, out nint sid);
    [DllImport("userenv.dll", CharSet = CharSet.Unicode, ExactSpelling = true)]
    private static extern int DeriveAppContainerSidFromAppContainerName(string name, out nint sid);
    [DllImport("userenv.dll", CharSet = CharSet.Unicode, ExactSpelling = true)]
    internal static extern int DeleteAppContainerProfile(string name);
    [DllImport("advapi32.dll", ExactSpelling = true)]
    internal static extern nint FreeSid(nint sid);
    [DllImport("advapi32.dll", SetLastError = true, ExactSpelling = true)]
    private static extern bool OpenProcessToken(nint process, uint access, out SafeFileHandle token);
    [DllImport("advapi32.dll", SetLastError = true, ExactSpelling = true)]
    private static extern bool GetTokenInformation(SafeFileHandle token, int informationClass, out uint value, uint size, out uint required);
    [DllImport("advapi32.dll", EntryPoint = "GetTokenInformation", SetLastError = true, ExactSpelling = true)]
    private static extern bool GetTokenGroups(SafeFileHandle token, int informationClass, nint value, uint size, out uint required);
    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool CreatePipe(out SafeFileHandle read, out SafeFileHandle write, ref SecurityAttributes attributes, uint size);
    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool SetHandleInformation(SafeFileHandle handle, uint mask, uint flags);
    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool InitializeProcThreadAttributeList(nint list, int count, uint flags, ref nuint size);
    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool UpdateProcThreadAttribute(nint list, uint flags, nuint attribute, nint data, nuint size, nint previous, nint returned);
    [DllImport("kernel32.dll")]
    private static extern void DeleteProcThreadAttributeList(nint list);
    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode, ExactSpelling = true)]
    private static extern bool CreateProcessW(string application, StringBuilder command, nint processAttributes, nint threadAttributes,
        bool inherit, uint flags, nint environment, string directory, ref StartupEx startup, out ProcessInfo info);
    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool AssignProcessToJobObject(nint job, nint process);
    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool IsProcessInJob(nint process, nint job, [MarshalAs(UnmanagedType.Bool)] out bool result);
    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern uint ResumeThread(nint thread);
    [DllImport("kernel32.dll")]
    private static extern bool TerminateProcess(nint process, uint exitCode);
    [DllImport("kernel32.dll")]
    private static extern bool CloseHandle(nint handle);
}
