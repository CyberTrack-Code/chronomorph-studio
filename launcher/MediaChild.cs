using System.ComponentModel;
using System.Runtime.InteropServices;
using System.Security.Cryptography;

namespace ChronoMorph;

internal static partial class MediaChild
{
    private const uint ActiveProcess = 0x8;
    private const uint ProcessTime = 0x2;
    private const uint ProcessMemory = 0x100;
    private const uint KillOnClose = 0x2000;

    [StructLayout(LayoutKind.Sequential)]
    private struct BasicLimits
    {
        public long PerProcessUserTimeLimit, PerJobUserTimeLimit;
        public uint LimitFlags;
        public nuint MinimumWorkingSetSize, MaximumWorkingSetSize;
        public uint ActiveProcessLimit;
        public nuint Affinity;
        public uint PriorityClass, SchedulingClass;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct ProcessIo
    {
        public ulong ReadOperationCount, WriteOperationCount, OtherOperationCount;
        public ulong ReadTransferCount, WriteTransferCount, OtherTransferCount;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct ExtendedLimits
    {
        public BasicLimits BasicLimitInformation;
        public ProcessIo IoInfo;
        public nuint ProcessMemoryLimit, JobMemoryLimit, PeakProcessMemoryUsed, PeakJobMemoryUsed;
    }

    [LibraryImport("kernel32.dll", SetLastError = true)]
    private static partial nint CreateJobObjectW(nint attributes, nint name);
    [LibraryImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static partial bool SetInformationJobObject(nint job, int kind, ref ExtendedLimits info, uint length);
    [LibraryImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static partial bool QueryInformationJobObject(nint job, int kind, out ExtendedLimits info, uint length, out uint read);
    [LibraryImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static partial bool CloseHandle(nint handle);

    internal static async Task<int> Run(string operation)
    {
        string? root = Environment.GetEnvironmentVariable("CHRONOMORPH_DECODER_ROOT");
        string? profile = Environment.GetEnvironmentVariable("CHRONOMORPH_DECODER_PROFILE");
        if (root is null || profile is null || !Path.IsPathFullyQualified(root)) return 2;
        nint job = BoundedJob(TimeSpan.FromSeconds(6), 768 * 1024 * 1024);
        if (job == 0) return 2;
        try
        {
            var child = DecoderSandbox.Start(root, profile, operation, job);
            using var process = child.Process;
            using Stream childInput = child.Input, childOutput = child.Output, childError = child.Error;
            using var deadline = new CancellationTokenSource(TimeSpan.FromSeconds(7.5));
            var input = Relay(Console.OpenStandardInput(), childInput, 8 * 1024 * 1024,
                deadline.Token, closeWriter: true);
            var output = Relay(childOutput, Console.OpenStandardOutput(), 3_145_736,
                deadline.Token, closeWriter: false);
            var error = Relay(childError, Environment.GetEnvironmentVariable("CHRONOMORPH_MEDIA_DIAGNOSTICS") == "1"
                ? Console.OpenStandardError() : Stream.Null, 64 * 1024, deadline.Token, closeWriter: false);
            await Task.WhenAll(input, output, error, process.WaitForExitAsync(deadline.Token)).WaitAsync(deadline.Token);
            return process.ExitCode;
        }
        catch (Exception error) when (error is IOException or OperationCanceledException or Win32Exception)
        {
            if (Environment.GetEnvironmentVariable("CHRONOMORPH_MEDIA_DIAGNOSTICS") == "1")
                Console.Error.WriteLine("decoder " + error.GetType().Name + " 0x" + error.HResult.ToString("X8") + " " + error.Message);
            return 2;
        }
        finally { CloseHandle(job); }
    }

    internal static nint BoundedJob(TimeSpan cpu, nuint memory)
    {
        nint job = CreateJobObjectW(0, 0);
        if (job == 0) return 0;
        var limits = new ExtendedLimits
        {
            BasicLimitInformation = new BasicLimits
            {
                LimitFlags = ActiveProcess | ProcessTime | ProcessMemory | KillOnClose,
                ActiveProcessLimit = 1,
                PerProcessUserTimeLimit = cpu.Ticks,
            },
            ProcessMemoryLimit = memory,
        };
        uint size = (uint)Marshal.SizeOf<ExtendedLimits>();
        if (SetInformationJobObject(job, 9, ref limits, size)
            && QueryInformationJobObject(job, 9, out var observed, size, out _)
            && (observed.BasicLimitInformation.LimitFlags & limits.BasicLimitInformation.LimitFlags) == limits.BasicLimitInformation.LimitFlags
            && observed.BasicLimitInformation.ActiveProcessLimit == 1 && observed.ProcessMemoryLimit == memory
            && observed.BasicLimitInformation.PerProcessUserTimeLimit == cpu.Ticks)
            return job;
        CloseHandle(job);
        return 0;
    }

    internal static nuint PeakProcessMemory(nint job) =>
        QueryInformationJobObject(job, 9, out var limits, (uint)Marshal.SizeOf<ExtendedLimits>(), out _)
            ? limits.PeakProcessMemoryUsed : 0;

    internal static void ReleaseJob(nint job) => CloseHandle(job);

    internal static async Task Relay(Stream input, Stream output, int cap, CancellationToken token, bool closeWriter)
    {
        byte[] rented = new byte[64 * 1024];
        try
        {
            int count;
            while ((count = await input.ReadAsync(rented, token)) != 0)
            {
                cap -= count;
                if (cap < 0) throw new IOException("Media pipe cap exceeded.");
                await output.WriteAsync(rented.AsMemory(0, count), token);
                CryptographicOperations.ZeroMemory(rented.AsSpan(0, count));
            }
            await output.FlushAsync(token);
        }
        finally
        {
            CryptographicOperations.ZeroMemory(rented);
            if (closeWriter) output.Dispose();
        }
    }
}
