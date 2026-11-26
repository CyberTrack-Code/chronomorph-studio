import {timingSafeEqual, createHash} from "node:crypto";
import {NextResponse, type NextRequest} from "next/server";

export function proxy(request: NextRequest) {
  const expected = new URL(process.env.STUDIO_ORIGIN || "http://127.0.0.1:3000");
  const token = process.env.STUDIO_PROXY_TOKEN || "";
  const supplied = request.headers.get("x-chronomorph-proxy") || "";
  const digest = (value: string) => createHash("sha256").update(value).digest();
  if (request.headers.get("host") !== expected.host || request.headers.has("next-action") ||
      (expected.protocol === "https:" && (token.length < 32 || !timingSafeEqual(digest(token), digest(supplied))))) {
    return new NextResponse("Request origin is not permitted.", {status: 403, headers: {"Cache-Control":"no-store"}});
  }
  if (request.nextUrl.pathname === "/_next/image") return new NextResponse(null, {status: 404});
  return NextResponse.next();
}
