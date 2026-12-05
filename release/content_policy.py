"""Canonical payload identity shared by the offline publisher and its tests."""
from hashlib import sha256


def payload_digest(entries):
    digest = sha256()
    ordered = sorted((entry["path"].encode("utf-8").hex().upper(), entry) for entry in entries)
    for path, entry in ordered:
        digest.update(f'{path}:{entry["size"]}:{entry["sha256"].lower()}\n'.encode("ascii"))
    return digest.hexdigest()


def content_manifest(entries, epoch, revision, policy):
    digest = payload_digest(entries)
    approved = next((row for row in policy["revisions"] if row["content_revision"] == revision), None)
    if digest in policy["revoked_payload_sha256"]:
        raise ValueError("The payload digest is explicitly revoked.")
    if (not approved or revision < policy["minimum_content_revision"]
            or approved["payload_sha256"] != digest):
        raise ValueError(f"Payload SHA-256 {digest} is absent from approved revision {revision}.")
    return {"schema": 2, "platform": "win-x64", "epoch": epoch, "files": entries,
            "content_revision": revision, "parent_payload_sha256": approved["parent_payload_sha256"]}
