import type {NextRequest} from "next/server";
import {jobs} from "@/lib/server/jobs";
import {failure, json, privateHeaders, requireSession} from "@/lib/server/security";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";
type Context = {params: Promise<{id: string}>};
export async function GET(request: NextRequest, {params}: Context) {
  try { return json(jobs.public(jobs.find(requireSession(request), (await params).id))); }
  catch (error) { return failure(error); }
}
export async function DELETE(request: NextRequest, {params}: Context) {
  try {
    jobs.remove(jobs.find(requireSession(request), (await params).id));
    return new Response(null, {status: 204, headers: privateHeaders});
  } catch (error) { return failure(error); }
}
