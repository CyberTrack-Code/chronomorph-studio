using System.Diagnostics;
using System.Globalization;
using System.Reflection;
using System.Security.Cryptography;
using System.Text.Json;
using static ReleaseProof;

internal static class Installer
{
    private static int Main(string[] args)
    {
        try
        {
            if (!OperatingSystem.IsWindows() || !Environment.Is64BitProcess)
                throw new InvalidOperationException("Windows x64 is required.");
            if (args.Length != 2)
                throw new ArgumentException("Usage: ChronoMorphInstaller <signed-bundle-directory> <installation-store>");
            Install(Path.GetFullPath(args[0]), Path.GetFullPath(args[1]));
            return 0;
        }
        catch (Exception error)
        {
            Console.Error.WriteLine(error.Message);
            return 1;
        }
    }

    private static void Install(string bundle, string store)
    {
        CheckAncestors(bundle);
        CheckAncestors(store);
        if (Inside(bundle, store) || Inside(store, bundle))
            throw new InvalidOperationException("Select an installation store outside the bundle.");
        var proof = Read(bundle, "manifest.json", "manifest.ed25519");
        var manifest = proof.Manifest;
        string? minimum = Assembly.GetExecutingAssembly().GetCustomAttributes<AssemblyMetadataAttribute>()
            .SingleOrDefault(item => item.Key == "ChronoMorphMinimumEpoch")?.Value;
        if (!long.TryParse(minimum, NumberStyles.None, CultureInfo.InvariantCulture, out long minimumEpoch) ||
            minimumEpoch < 1 || manifest.Epoch < minimumEpoch)
            throw new InvalidDataException("The signed release predates this installer.");
        if (manifest is not { Schema: 2, ContentRevision: > 0 })
            throw new InvalidDataException("The signed release requires the approved content revision format.");
        string payloadDigest = ContentPolicy.Authorize(manifest);
        RequireWorkstationLayout(manifest, Index(manifest.Files));
        string manifestHash = Convert.ToHexString(SHA256.HashData(proof.Bytes));
        Console.WriteLine("Verified Ed25519 signature, public key SHA-256 " + proof.PublicKeySha256);
        Console.WriteLine($"Authorized content revision {manifest.ContentRevision}, payload SHA-256 {payloadDigest}.");

        Directory.CreateDirectory(store);
        string lockPath = Path.Combine(store, ".install.lock");
        CheckRegularIfPresent(lockPath);
        using var installLock = new FileStream(lockPath, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None);
        CheckRecordedEpoch(Path.Combine(store, "epoch.json"), manifest, manifestHash, payloadDigest);
        foreach (string directory in Directory.EnumerateDirectories(store))
        {
            if (!long.TryParse(Path.GetFileName(directory), NumberStyles.None, CultureInfo.InvariantCulture, out long installed) ||
                installed < 1)
                continue;
            CheckAncestors(directory);
            CheckRecordedEpoch(Path.Combine(directory, ".verified-epoch.json"), manifest, manifestHash, payloadDigest, installed);
        }
        string version = Path.Combine(store, manifest.Epoch.ToString(CultureInfo.InvariantCulture));
        if (Path.Exists(version))
            throw new IOException("The release epoch already has an installation directory.");
        string staging = Path.Combine(store, ".pending-" + manifest.Epoch.ToString(CultureInfo.InvariantCulture));
        if (Path.Exists(staging))
            throw new IOException("The installation store contains a pending directory for this epoch.");
        Directory.CreateDirectory(staging);
        try
        {
            VerifyAndCopy(Path.Combine(bundle, "payload"), staging, manifest.Files);
            Console.WriteLine($"Verified SHA-256 and size of all {manifest.Files.Length} signed payload files.");
            InstallWheels(staging);
            if (manifest.Epoch >= 10)
            {
                File.WriteAllBytes(Path.Combine(staging, ".installed-manifest.json"), proof.Bytes);
                File.WriteAllBytes(Path.Combine(staging, ".installed-manifest.ed25519"), proof.Signature);
            }
            string pendingState = Path.Combine(staging, ".verified-epoch.json");
            File.WriteAllBytes(pendingState, JsonSerializer.SerializeToUtf8Bytes(
                new EpochState(manifest.Epoch, manifestHash, manifest.ContentRevision, payloadDigest), StateJson));
            CheckNativeActivation(staging, manifest.ContentRevision > 10);
            // Publish the verified epoch receipt and its app in the same rename.
            Directory.Move(staging, version);
            Console.WriteLine("Installed " + version);
        }
        finally
        {
            if (Directory.Exists(staging))
                Directory.Delete(staging, recursive: true);
        }
    }

    private static void CheckRecordedEpoch(string path, ReleaseManifest manifest, string hash, string payloadDigest,
        long? directoryEpoch = null)
    {
        CheckRegularIfPresent(path);
        if (!File.Exists(path)) return;
        var state = JsonSerializer.Deserialize<EpochState>(ReadSmall(path, 4096), StateJson);
        if (state is not { Epoch: > 0, ManifestSha256.Length: 64, ContentRevision: >= 0 } ||
            (state.ContentRevision == 0 ? state.PayloadSha256 is not null : state.PayloadSha256 is not { Length: 64 }) ||
            (directoryEpoch.HasValue && directoryEpoch.Value != state.Epoch))
            throw new InvalidDataException("The release epoch state is invalid.");
        if (state.Epoch > manifest.Epoch || state.Epoch == manifest.Epoch && state.ManifestSha256 != hash ||
            state.ContentRevision > manifest.ContentRevision ||
            state.ContentRevision == manifest.ContentRevision && state.PayloadSha256 != payloadDigest)
            throw new InvalidDataException("The signed release would roll back or replace the recorded epoch.");
    }

    private static bool Inside(string parent, string path)
    {
        string relative = Path.GetRelativePath(parent, path);
        return !Path.IsPathRooted(relative) && relative != ".." && !relative.StartsWith("..\\", StringComparison.Ordinal);
    }

    private static void VerifyAndCopy(string payload, string destination, PayloadFile[] files)
    {
        CheckAncestors(payload);
        var expected = Index(files);
        var pending = new Stack<string>();
        pending.Push(payload);
        byte[] buffer = new byte[1024 * 1024];
        while (pending.TryPop(out string? directory))
        {
            foreach (string entry in Directory.EnumerateFileSystemEntries(directory))
            {
                FileAttributes attributes = File.GetAttributes(entry);
                if ((attributes & FileAttributes.ReparsePoint) != 0)
                    throw new InvalidDataException("A payload entry is a reparse point.");
                if ((attributes & FileAttributes.Directory) != 0)
                {
                    pending.Push(entry);
                    continue;
                }
                string relative = Path.GetRelativePath(payload, entry).Replace('\\', '/');
                if (!expected.Remove(relative, out PayloadFile? file))
                    throw new InvalidDataException("Unexpected payload file " + relative);
                string target = Path.Combine(destination, relative);
                Directory.CreateDirectory(Path.GetDirectoryName(target)!);
                using var source = File.Open(entry, FileMode.Open, FileAccess.Read, FileShare.Read);
                if (source.Length != file.Size)
                    throw new InvalidDataException("Size mismatch for " + relative);
                using var output = File.Open(target, FileMode.CreateNew, FileAccess.Write, FileShare.None);
                using var digest = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
                int read;
                while ((read = source.Read(buffer)) > 0)
                {
                    digest.AppendData(buffer, 0, read);
                    output.Write(buffer, 0, read);
                }
                if (!string.Equals(Convert.ToHexString(digest.GetHashAndReset()), file.Sha256, StringComparison.OrdinalIgnoreCase))
                    throw new InvalidDataException("SHA-256 mismatch for " + relative);
            }
        }
        if (expected.Count != 0)
            throw new InvalidDataException("Missing signed payload file " + expected.Keys.First());
    }

    private static void InstallWheels(string root)
    {
        string python = Path.Combine(root, ".runtime", "hd-offline", "python", "python.exe");
        var start = new ProcessStartInfo(python) { WorkingDirectory = root, UseShellExecute = false };
        start.ArgumentList.Add("-I");
        start.ArgumentList.Add("-B");
        start.ArgumentList.Add(Path.Combine(root, "install-wheels.py"));
        foreach (string name in start.Environment.Keys.ToArray())
            if (name.StartsWith("PYTHON", StringComparison.OrdinalIgnoreCase) || name.StartsWith("PIP_", StringComparison.OrdinalIgnoreCase))
                start.Environment.Remove(name);
        using Process process = Process.Start(start) ?? throw new InvalidOperationException("Could not launch verified Python.");
        process.WaitForExit();
        if (process.ExitCode != 0)
            throw new InvalidOperationException("Signed offline wheel installation failed.");
    }

    private static void CheckNativeActivation(string root, bool requireInstalledBuild)
    {
        var start = new ProcessStartInfo(Path.Combine(root, "ChronoMorph.exe"))
            { WorkingDirectory = root, UseShellExecute = false, CreateNoWindow = true };
        foreach (string name in start.Environment.Keys.ToArray())
        {
            if (name.StartsWith("CHRONOMORPH_", StringComparison.OrdinalIgnoreCase) ||
                name.StartsWith("WEBVIEW2_", StringComparison.OrdinalIgnoreCase) ||
                name is "npm_node_execpath" or "NODE_OPTIONS" or "NODE_PATH")
                start.Environment.Remove(name);
        }
        if (requireInstalledBuild) Run("--verify-installation");
        Run("--canary");
        Console.WriteLine("Signed native startup canary passed before recording the new epoch.");

        void Run(string mode)
        {
            start.ArgumentList.Clear();
            start.ArgumentList.Add(mode);
            using Process process = Process.Start(start) ?? throw new InvalidOperationException("Could not start the verified native launcher.");
            if (!process.WaitForExit(120_000))
            {
                process.Kill(entireProcessTree: true);
                process.WaitForExit();
                throw new InvalidOperationException("The signed native startup canary timed out before activation.");
            }
            if (process.ExitCode != 0)
                throw new InvalidOperationException($"The signed native startup {mode} exited {process.ExitCode} before activation.");
        }
    }
}
