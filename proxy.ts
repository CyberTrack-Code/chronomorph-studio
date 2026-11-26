import { NextResponse, type NextRequest } from "next/server";
import { loopback } from "./lib/http";

export function proxy(request: NextRequest) {
  let origin: URL;
  try { origin = loopback(process.env.STUDIO_ORIGIN || "http://127.0.0.1:3000", "http"); }
  catch { return new NextResponse("Invalid studio origin configuration.", { status: 503 }); }
  if (request.headers.get("host") !== origin.host || request.headers.has("next-action")) {
    return new NextResponse("Request host or action is not permitted.", { status: 403, headers: { "Cache-Control": "no-store" } });
  }
  if (request.nextUrl.pathname === "/_next/image") return new NextResponse(null, { status: 404 });
  return NextResponse.next();
}
