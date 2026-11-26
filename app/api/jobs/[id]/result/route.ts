import type {NextRequest} from "next/server";
import {jobs} from "@/lib/server/jobs";
import {failure, privateHeaders, requireSession, StudioError} from "@/lib/server/security";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";
export async function GET(request: NextRequest, {params}: {params: Promise<{id: string}>}) {
  try {
    const job = jobs.find(requireSession(request), (await params).id);
    if (!job.image) throw new StudioError(404, "This render has no available image.");
    return new Response(new Uint8Array(job.image), {headers: {
      ...privateHeaders, "Content-Type": "image/jpeg", "Content-Security-Policy": "default-src 'none'",
      "Cross-Origin-Resource-Policy": "same-origin",
    }});
  } catch (error) { return failure(error); }
}
