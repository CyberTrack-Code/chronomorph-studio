import type {NextRequest} from "next/server";
import {jobs} from "@/lib/server/jobs";
import {upload} from "@/lib/server/images";
import {failure, json, requireSession, StudioError} from "@/lib/server/security";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";
export async function POST(request: NextRequest) {
  let release: (() => void) | undefined;
  let photos: Buffer[] = [];
  try {
    const owner = requireSession(request);
    const status = jobs.status(true);
    if (!status.local && !status.cloud) throw new StudioError(503, "Connect a render engine first.");
    release = jobs.admitUpload();
    const body = await upload(request);
    photos = body.photos;
    if (requireSession(request) !== owner || request.signal.aborted) throw new StudioError(401, "Upload session expired.");
    const job = jobs.submit(owner, body.payload, photos);
    photos = [];
    return json(job, 202);
  } catch (error) { return failure(error); }
  finally { release?.(); photos.forEach(photo => photo.fill(0)); }
}
