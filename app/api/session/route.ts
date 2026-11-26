import type {NextRequest} from "next/server";
import {config} from "@/lib/server/config";
import {jobs} from "@/lib/server/jobs";
import {boundary, failure, json, makeSession, revokeSession, sameSecret, session, StudioError} from "@/lib/server/security";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";
const globals = globalThis as typeof globalThis & {studioLogin?: {start: number; count: number}};
export async function GET(request: NextRequest) {
  try {
    boundary(request);
    return json(jobs.status(Boolean(session(request))));
  } catch (error) { return failure(error); }
}
export async function POST(request: NextRequest) {
  try {
    boundary(request);
    if (!config.authConfigured) throw new StudioError(503, "Set the studio operator token before rendering.");
    if (session(request)) return json(jobs.status(true));
    const now = Date.now();
    if (!globals.studioLogin || now - globals.studioLogin.start >= 60_000) globals.studioLogin = {start: now, count: 0};
    if (++globals.studioLogin.count > 8) throw new StudioError(429, "Too many unlock attempts. Try again in a minute.");
    const candidate = request.headers.get("x-studio-token") ?? "";
    if (candidate.length > 256 || !sameSecret(candidate, config.operator)) throw new StudioError(401, "The studio token is incorrect.");
    return json(jobs.status(true), 200, {"Set-Cookie": makeSession()});
  } catch (error) { return failure(error); }
}
export async function DELETE(request: NextRequest) {
  try {
    boundary(request);
    const id = session(request);
    if (id) jobs.removeOwner(id);
    return json(jobs.status(false), 200, {"Set-Cookie": revokeSession(id)});
  } catch (error) { return failure(error); }
}
