import { boundedBody, errorResponse, json, MAX_REQUEST, requestProof, sameOrigin, StudioError } from "../../../lib/http";
import { controlsSchema, modeSchema } from "../../../lib/controls";
import { sanitizePhoto } from "../../../lib/photos";
import { studio } from "../../../lib/jobs";
import { localEvidence } from "../../../lib/release";
import { multipart, multipartBoundary } from "../../../lib/multipart";
import { issueIntakeSession, requireIntakeSession } from "../../../lib/intake-session";
import { intakeSchema } from "../../../lib/trajectory";

export const runtime = "nodejs";

export async function GET(request: Request) {
  try {
    sameOrigin(request);
    const authorized = request.headers.get("x-studio-intent") === "boot" &&
      request.headers.get("sec-fetch-site") === "same-origin";
    return json({ ...studio().status(), ...(authorized ? { proof: requestProof(),
      intakeSession:issueIntakeSession(request.headers.get("x-intake-session")) } : {}) });
  } catch (error) { return errorResponse(error); }
}

export async function POST(request: Request) {
  try {
    sameOrigin(request);
    const key = request.headers.get("idempotency-key") || "";
    if (!/^[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}$/i.test(key)) throw new StudioError("A UUID Idempotency-Key is required.");
    const boundary = multipartBoundary(request.headers.get("content-type") ?? "");
    const length = request.headers.get("content-length");
    if (length !== null && (!/^\d{1,9}$/.test(length) || Number(length) > MAX_REQUEST)) {
      throw new StudioError("Upload length is invalid or too large.", 413);
    }
    const current = studio();
    return await current.ingress(async () => {
      const binary = await boundedBody(request.body, MAX_REQUEST);
      const clean: Buffer[] = [];
      let transferred = false;
      try {
        const { fields, photos } = multipart(binary, boundary);
        const mode = modeSchema.safeParse(fields.get("mode"));
        if (!mode.success) throw new StudioError("Choose a rendering mode.");
        const profile = fields.get("intake");
        let intake;
        let session;
        if (profile !== undefined) {
          if (mode.data === "cloud") throw new StudioError("Timeline inputs are local only.",422,"INTAKE_LOCAL");
          session = requireIntakeSession(request.headers.get("x-intake-session"));
          try { intake = intakeSchema.parse(JSON.parse(profile)); }
          catch { throw new StudioError("Timeline metadata is invalid.",422,"INTAKE_SCHEMA"); }
          if (intake.visits.length !== photos.length) throw new StudioError("Timeline slots must match the photo count.",422,"INTAKE_SLOTS");
        }
        if (mode.data !== "demo" && !localEvidence()) throw new StudioError("A signed and isolated live release is required.", 503, "RELEASE_DISABLED");
        if (mode.data === "cloud" && fields.get("consent") !== "yes") throw new StudioError("Confirm sending photos to Replicate.");
        let input: unknown;
        try { input = JSON.parse(fields.get("controls") || ""); }
        catch { throw new StudioError("Invalid portrait settings."); }
        const controls = controlsSchema.safeParse(input);
        if (!controls.success) throw new StudioError("Portrait settings are outside the supported range.");
        if (photos.length < 1) throw new StudioError("Upload one to three reference photos.");
        const launcher = mode.data === "demo" ? undefined : process.env.STUDIO_MEDIA_LAUNCHER;
        for (const photo of photos) {
          try { clean.push(await sanitizePhoto(photo.bytes, photo.type, launcher)); }
          finally { photo.bytes.fill(0); }
        }
        if (new URL(request.url).searchParams.has("inspect")) return json(await current.inspect(clean,controls.data));
        const submission = await current.submit(key, mode.data, controls.data, clean,intake,session);
        transferred = submission.ownsImages;
        return json(submission.view, transferred ? 202 : 200);
      } finally {
        binary.fill(0);
        if (!transferred) for (const image of clean) image.fill(0);
      }
    });
  } catch (error) { return errorResponse(error); }
}

export async function DELETE(request: Request) {
  try {
    sameOrigin(request);
    studio().clearSession(requireIntakeSession(request.headers.get("x-intake-session")));
    return json({removed:true});
  } catch (error) { return errorResponse(error); }
}
