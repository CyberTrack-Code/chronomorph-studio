using System.Diagnostics;
using System.Security.Cryptography;
using System.Text.Json;
using static ReleaseProof;

namespace ChronoMorph;

internal static class InstalledPayload
{
#if CHRONOMORPH_INSTALLED
    internal static readonly bool Required = true;
#else
    internal static readonly bool Required = false;
#endif
    private const string ManifestName = ".installed-manifest.json";
    private const string SignatureName = ".installed-manifest.ed25519";
    private const string StateName = ".verified-epoch.json";
    private const string InventoryName = ".runtime/installed-wheel-files.json";

    internal static void Verify(string root)
    {
        var stopwatch = Stopwatch.StartNew();
        CheckAncestors(root);
        var proof = Read(root, ManifestName, SignatureName);
        var manifest = proof.Manifest;
        if (manifest is not { Schema: 2, Epoch: >= 10, ContentRevision: >= 10 })
            throw new InvalidDataException("The installed release predates this launcher's verification policy.");
        var state = JsonSerializer.Deserialize<EpochState>(ReadSmall(Path.Combine(root, StateName), 4096), StateJson);
        var expected = Index(manifest.Files);
        RequireWorkstationLayout(manifest, expected);
        var manifestHash = Convert.ToHexString(SHA256.HashData(proof.Bytes));
        if (state != new EpochState(manifest.Epoch, manifestHash, manifest.ContentRevision, ContentPolicy.PayloadDigest(manifest.Files)))
            throw new InvalidDataException("The installed epoch receipt does not match the signed manifest.");

        if (!expected.TryGetValue(InventoryName, out var inventoryFile))
            throw new InvalidDataException("The signed installed-wheel inventory is missing.");
        string inventoryPath = Path.Combine(root, InventoryName);
        CheckAncestors(Path.GetDirectoryName(inventoryPath)!);
        var inventory = ReadSmall(inventoryPath, 16 * 1024 * 1024);
        if (inventory.LongLength != inventoryFile.Size ||
            !Convert.ToHexString(SHA256.HashData(inventory)).Equals(inventoryFile.Sha256, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("SHA-256 mismatch for " + InventoryName);
        var wheelFiles = JsonSerializer.Deserialize<PayloadFile[]>(inventory, ContentPolicy.Json)
            ?? throw new InvalidDataException("The signed installed-wheel inventory is invalid.");

        // Only these three separately authenticated proof files are outside the signed payload inventory.
        var metadata = new HashSet<string>(StringComparer.OrdinalIgnoreCase) { ManifestName, SignatureName, StateName };
        var files = Index(manifest.Files.Concat(wheelFiles));
        var discovered = new List<(string Path, PayloadFile Expected)>(files.Count);
        var pending = new Stack<string>();
        pending.Push(root);
        while (pending.TryPop(out string? directory))
        {
            foreach (string path in Directory.EnumerateFileSystemEntries(directory))
            {
                var attributes = File.GetAttributes(path);
                if ((attributes & FileAttributes.ReparsePoint) != 0)
                    throw new InvalidDataException("An installed payload entry is a reparse point.");
                if ((attributes & FileAttributes.Directory) != 0)
                {
                    pending.Push(path);
                    continue;
                }
                string relative = Path.GetRelativePath(root, path).Replace('\\', '/');
                if (metadata.Remove(relative)) continue;
                if (!files.Remove(relative, out var file))
                    throw new InvalidDataException("Unexpected installed payload file " + relative);
                discovered.Add((path, file));
            }
        }
        if (metadata.Count > 0 || files.Count > 0)
            throw new InvalidDataException("Missing installed payload file " + (metadata.FirstOrDefault() ?? files.Keys.First()));

        // Long streams start first so a few multi-GiB model or wheel files do not serialize the tail.
        try
        {
            Parallel.ForEach(discovered.OrderByDescending(entry => entry.Expected.Size),
                new ParallelOptions { MaxDegreeOfParallelism = 8 }, entry =>
            {
                CheckAncestors(Path.GetDirectoryName(entry.Path)!);
                CheckRegularIfPresent(entry.Path);
                using var stream = new FileStream(entry.Path, FileMode.Open, FileAccess.Read, FileShare.Read,
                    bufferSize: 1024 * 1024, FileOptions.SequentialScan);
                if (stream.Length != entry.Expected.Size)
                    throw new InvalidDataException("Size mismatch for " + entry.Expected.Path);
                if (!Convert.ToHexString(SHA256.HashData(stream)).Equals(entry.Expected.Sha256, StringComparison.OrdinalIgnoreCase))
                    throw new InvalidDataException("SHA-256 mismatch for " + entry.Expected.Path);
            });
        }
        catch (AggregateException error)
        {
            throw new InvalidDataException(error.Flatten().InnerExceptions[0].Message, error);
        }

        Console.Error.WriteLine(FormattableString.Invariant(
            $"Installed release verified Ed25519 and SHA-256, epoch={manifest.Epoch}, payload={manifest.Files.Length}, expanded={wheelFiles.Length}, bytes={discovered.Sum(entry => entry.Expected.Size)}, elapsed_ms={stopwatch.Elapsed.TotalMilliseconds:F3}"));
    }
}
