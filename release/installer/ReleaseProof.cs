using System.Reflection;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.RegularExpressions;
using Org.BouncyCastle.Crypto.Parameters;
using Org.BouncyCastle.Crypto.Signers;

internal static class ReleaseProof
{
    internal const string WorkstationAbi = ".runtime/hd-offline/workstation-abi.json";
    private static readonly Regex ReservedName = new(@"^(CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])(?:\.|$)",
        RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);
    internal static readonly JsonSerializerOptions StateJson = new() { PropertyNamingPolicy = JsonNamingPolicy.CamelCase };
    internal sealed record EpochState(long Epoch, string ManifestSha256, long ContentRevision = 0, string? PayloadSha256 = null);
    internal sealed record SignedManifest(ReleaseManifest Manifest, byte[] Bytes, byte[] Signature, string PublicKeySha256);

    internal static SignedManifest Read(string directory, string manifestName, string signatureName)
    {
        var bytes = ReadSmall(Path.Combine(directory, manifestName), 16 * 1024 * 1024);
        var signature = ReadSmall(Path.Combine(directory, signatureName), 64);
        using Stream keyStream = Assembly.GetExecutingAssembly().GetManifestResourceStream("ChronoMorph.ReleasePublicKey")
            ?? throw new InvalidOperationException("The release public key is missing.");
        using var keyReader = new StreamReader(keyStream);
        byte[] key = Convert.FromBase64String(keyReader.ReadToEnd().Trim());
        var verifier = new Ed25519Signer();
        verifier.Init(false, new Ed25519PublicKeyParameters(key, 0));
        verifier.BlockUpdate(bytes, 0, bytes.Length);
        if (signature.Length != 64 || !verifier.VerifySignature(signature))
            throw new InvalidDataException("The release manifest Ed25519 signature is invalid.");
        var manifest = JsonSerializer.Deserialize<ReleaseManifest>(bytes, ContentPolicy.Json);
        if (manifest is not { Epoch: > 0, Platform: "win-x64", Files.Length: > 0 })
            throw new InvalidDataException("The signed release manifest is unsupported.");
        return new(manifest, bytes, signature, Convert.ToHexString(SHA256.HashData(key)));
    }

    internal static void CheckAncestors(string path)
    {
        for (DirectoryInfo? directory = new DirectoryInfo(path); directory is not null; directory = directory.Parent)
            if (directory.Exists && (directory.Attributes & FileAttributes.ReparsePoint) != 0)
                throw new InvalidDataException("Release directories cannot contain reparse points.");
    }

    internal static void CheckRegularIfPresent(string path)
    {
        if (Path.Exists(path) && (File.GetAttributes(path) & (FileAttributes.ReparsePoint | FileAttributes.Directory)) != 0)
            throw new InvalidDataException("Expected a regular release file.");
    }

    internal static byte[] ReadSmall(string path, int maximum)
    {
        CheckRegularIfPresent(path);
        using var stream = File.Open(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        if (stream.Length > maximum)
            throw new InvalidDataException("Release metadata exceeds its size limit.");
        byte[] content = new byte[checked((int)stream.Length)];
        stream.ReadExactly(content);
        return content;
    }

    internal static Dictionary<string, PayloadFile> Index(IEnumerable<PayloadFile> files)
    {
        var expected = new Dictionary<string, PayloadFile>(StringComparer.OrdinalIgnoreCase);
        foreach (PayloadFile file in files)
        {
            if (file.Path is null || file.Size < 0 || file.Sha256?.Length != 64 ||
                !file.Sha256.All(Uri.IsHexDigit) || !ValidRelative(file.Path) || !expected.TryAdd(file.Path, file))
                throw new InvalidDataException("The manifest has an invalid or repeated payload entry.");
        }
        return expected;
    }

    internal static void RequireWorkstationLayout(ReleaseManifest manifest, Dictionary<string, PayloadFile> files)
    {
        if (manifest.ContentRevision <= 10) return;
        if (manifest.Epoch <= 10 || manifest.ParentPayloadSha256 is not { Length: 64 } ||
            !manifest.ParentPayloadSha256.All(Uri.IsHexDigit) ||
            !files.TryGetValue(WorkstationAbi, out var profile) || profile.Size is < 1 or > 4096 ||
            !files.ContainsKey(".next/workstation-host.mjs") || !files.ContainsKey(".runtime/native-entry-required") ||
            files.Keys.Any(path => path.Equals("server.js", StringComparison.OrdinalIgnoreCase) ||
                path.StartsWith(".next/server/", StringComparison.OrdinalIgnoreCase)))
            throw new InvalidDataException("The signed workstation lacks its approved native layout or ABI profile.");
    }

    private static bool ValidRelative(string path) =>
        path.Split('/').All(part => part.Length > 0 && part != "." && part != ".."
            && !part.EndsWith(' ') && !part.EndsWith('.') && !ReservedName.IsMatch(part)
            && part.IndexOfAny(Path.GetInvalidFileNameChars()) < 0);
}
