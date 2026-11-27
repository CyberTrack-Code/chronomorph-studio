import { triangulateGarment, type GarmentFrame } from "../lib/clothed-silhouette";

export function garmentExample(): GarmentFrame {
  const canvas = document.createElement("canvas");
  canvas.width = 448;
  canvas.height = 560;
  const context = canvas.getContext("2d", { willReadFrequently: true });
  if (!context) throw Error("Canvas2D is unavailable.");
  const gradient = context.createLinearGradient(0, 0, 0, 560);
  gradient.addColorStop(0, "#254248");
  gradient.addColorStop(1, "#182329");
  context.fillStyle = gradient;
  context.fillRect(0, 0, 448, 560);
  context.fillStyle = "#344750";
  context.fillRect(0, 507, 448, 53);
  const cleanPlate = context.getImageData(0, 0, canvas.width, canvas.height);
  const contour = [[224,67],[248,77],[260,102],[257,132],[251,151],[299,165],[315,187],[322,279],[304,290],
    [289,229],[285,293],[293,359],[284,455],[295,500],[248,500],[236,460],[224,365],[211,463],[202,500],
    [154,500],[164,478],[165,420],[156,359],[165,286],[159,228],[143,289],[125,279],[132,189],
    [146,168],[197,151],[191,130],[190,98],[201,78]].map(([x, y]) => ({ x, y }));
  context.beginPath();
  for (const [index, point] of contour.entries()) {
    if (index === 0) context.moveTo(point.x, point.y);
    else context.lineTo(point.x, point.y);
  }
  context.closePath();
  context.clip();
  context.fillStyle = "#9d694f";
  context.fillRect(120, 64, 208, 98);
  const fabric = context.createLinearGradient(125, 0, 322, 0);
  fabric.addColorStop(0, "#8f9385");
  fabric.addColorStop(.45, "#d0c5ad");
  fabric.addColorStop(1, "#a19e8a");
  context.fillStyle = fabric;
  context.fillRect(120, 162, 210, 145);
  context.fillStyle = "#3d5365";
  context.fillRect(120, 307, 210, 200);
  context.fillStyle = "#1c272e";
  context.fillRect(120, 477, 210, 25);
  context.strokeStyle = "rgba(255,255,255,.16)";
  context.lineWidth = 2;
  for (const x of [168, 191, 253, 280]) {
    context.beginPath();
    context.moveTo(x, 171);
    context.lineTo(x - 4, 303);
    context.moveTo(x, 313);
    context.lineTo(x + 5, 475);
    context.stroke();
  }
  const image = context.getImageData(0, 0, canvas.width, canvas.height);
  canvas.width = 1;
  return { image, cleanPlate, outline: contour, crown: 67, floor: 500, waist: 266, hip: 333, center: 224,
    triangles: triangulateGarment(contour, 266, 333, 224) };
}
