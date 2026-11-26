import { errorResponse, json, sameOrigin } from "../../../../lib/http";
import { studio } from "../../../../lib/jobs";

export const runtime = "nodejs";
type Context = { params: Promise<{ id: string }> };

export async function GET(request: Request, { params }: Context) {
  try {
    sameOrigin(request);
    const id = (await params).id;
    const current = studio();
    if (new URL(request.url).searchParams.has("photo")) {
      return new Response(new Uint8Array(current.photo(id)), {
        headers: { "Content-Type": "image/jpeg", "Cache-Control": "private, no-store" }
      });
    }
    return json(current.view(id));
  } catch (error) { return errorResponse(error); }
}

export async function DELETE(request: Request, { params }: Context) {
  try {
    sameOrigin(request);
    studio().remove((await params).id);
    return json({ removed: true });
  } catch (error) { return errorResponse(error); }
}
