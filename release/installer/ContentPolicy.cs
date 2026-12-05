using System.Globalization;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

internal sealed record PayloadFile(string Path, long Size, string Sha256);
internal sealed record ReleaseManifest(int Schema, long Epoch, string Platform, PayloadFile[] Files,
    long ContentRevision, string? ParentPayloadSha256);

internal static class ContentPolicy
{
    private sealed record Revision(long ContentRevision, string PayloadSha256, string? ParentPayloadSha256);
    private sealed record Catalog(long MinimumContentRevision, Revision[] Revisions, string[] RevokedPayloadSha256);
    internal static readonly JsonSerializerOptions Json = new() { PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower };

    internal static string Authorize(ReleaseManifest manifest)
    {
        using Stream resource = Assembly.GetExecutingAssembly().GetManifestResourceStream("ChronoMorph.ReleaseContentPolicy")
            ?? throw new InvalidOperationException("The installer has no pinned content policy.");
        var catalog = JsonSerializer.Deserialize<Catalog>(resource, Json);
        if (catalog is not { MinimumContentRevision: > 0, Revisions.Length: > 0, RevokedPayloadSha256: not null })
            throw new InvalidDataException("The pinned content policy is invalid.");

        var digests = new HashSet<string>(StringComparer.Ordinal);
        Revision? previous = null, approved = null;
        foreach (Revision revision in catalog.Revisions)
        {
            if (revision.ContentRevision < 1 || !IsDigest(revision.PayloadSha256) || !digests.Add(revision.PayloadSha256)
                || revision.ParentPayloadSha256 != previous?.PayloadSha256
                || (previous is not null && revision.ContentRevision <= previous.ContentRevision))
                throw new InvalidDataException("The pinned content ancestry is invalid.");
            if (revision.ContentRevision == manifest.ContentRevision) approved = revision;
            previous = revision;
        }
        if (catalog.MinimumContentRevision > previous!.ContentRevision || catalog.RevokedPayloadSha256.Any(value => !IsDigest(value)))
            throw new InvalidDataException("The pinned content policy is invalid.");

        string digest = PayloadDigest(manifest.Files);
        if (catalog.RevokedPayloadSha256.Contains(digest, StringComparer.Ordinal))
            throw new InvalidDataException("The signed payload digest is explicitly revoked.");
        if (manifest.ContentRevision < catalog.MinimumContentRevision || approved is null ||
            digest != approved.PayloadSha256 || manifest.ParentPayloadSha256 != approved.ParentPayloadSha256)
            throw new InvalidDataException("The signed payload does not match approved content revision ancestry.");
        return digest;
    }

    private static bool IsDigest(string? value) =>
        value is { Length: 64 } && value.All(c => c is >= 'a' and <= 'f' or >= '0' and <= '9');

    // Hex encodes the UTF-8 path to give both build and verifier the same
    // ordinal sort and unambiguous separators, including for non-ASCII paths.
    internal static string PayloadDigest(PayloadFile[] files)
    {
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        var encoded = files.Select(file => (Path: Convert.ToHexString(Encoding.UTF8.GetBytes(file.Path)), File: file))
            .OrderBy(item => item.Path, StringComparer.Ordinal);
        foreach (var item in encoded)
        {
            string digest = item.File.Sha256.ToLowerInvariant();
            if (item.File.Size < 0 || !IsDigest(digest)) throw new InvalidDataException("Invalid content digest input.");
            string line = item.Path + ":" + item.File.Size.ToString(CultureInfo.InvariantCulture) + ":" + digest + "\n";
            hash.AppendData(Encoding.ASCII.GetBytes(line));
        }
        return Convert.ToHexStringLower(hash.GetHashAndReset());
    }
}
