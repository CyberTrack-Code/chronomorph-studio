// Lift the bundled synthetic portrait in linear light to exercise a measurable
// malar response. The same decoded source feeds both arms of every pair.
export default function installFullSignalPortrait() {
  const fetchOriginal = window.fetch.bind(window);
  window.fetch = async (resource, options) => {
    const response = await fetchOriginal(resource, options);
    if (resource !== "/portrait.webp" || !response.ok) return response;
    const image = await createImageBitmap(await response.blob());
    const surface = new OffscreenCanvas(image.width, image.height);
    const context = surface.getContext("2d");
    context.drawImage(image, 0, 0);
    image.close();
    const pixels = context.getImageData(0, 0, surface.width, surface.height);
    for (let channel = 0; channel < pixels.data.length; channel++) {
      if (channel % 4 === 3) continue;
      const value = pixels.data[channel] / 255;
      const linear = value <= .04045 ? value / 12.92 : ((value + .055) / 1.055) ** 2.4;
      pixels.data[channel] = 255 * (1.055 * (.22 + .58 * linear) ** (1 / 2.4) - .055);
    }
    context.putImageData(pixels, 0, 0);
    pixels.data.fill(0);
    const fixture = await surface.convertToBlob({ type: "image/png" });
    surface.width = surface.height = 1;
    return new Response(fixture, { headers: { "Content-Type": "image/png" } });
  };
}
