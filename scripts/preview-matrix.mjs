import sharp from "sharp";

const gaussian = (x, y, cx, cy, rx, ry) => Math.exp(-(((x-cx)/rx)**2 + ((y-cy)/ry)**2));
const clip = value => Math.max(0, Math.min(255, Math.round(value)));
const fields = ["age","elasticity","fullness","definition","neck","brow","hairLength","hairDensity","silver","facialHair","hydration","tan","fatigue","focal","temperature","grain"];

export async function previewMatrix(source, encoded) {
  const controls = JSON.parse(Buffer.from(encoded, "base64url").toString("utf8"));
  if (controls.matrixVersion !== 2 || fields.some(key => typeof controls[key] !== "number" || !Number.isFinite(controls[key]) || Math.abs(controls[key]) > 1)) {
    throw new Error("invalid preview matrix");
  }
  const { data, info: { width, height } } = await source.raw().toBuffer({ resolveWithObject: true });
  const output = Buffer.alloc(data.length);
  const warm = 2/3 - controls.temperature;
  const zoom = [0.96,1.02,1.10,1.19][Math.round(3*controls.focal)];
  let entropy = 21897;
  try {
    for (let row = 0; row < height; row++) {
      const y = (row+.5)/height;
      for (let column = 0; column < width; column++) {
        const x = (column+.5)/width;
        const skin = gaussian(x,y,.50,.50,.28,.34);
        const jaw = gaussian(x,y,.5,.59,.34,.19);
        const neck = gaussian(x,y,.5,.81,.37,.17);
        const eye = gaussian(x,y,.5,.37,.28,.075);
        const hair = gaussian(x,y,.5,.20,.39,.13+.10*controls.hairLength);
        const beard = gaussian(x,y,.5,.62,.21,.13);
        const widthBias = .032*controls.fullness*skin-.030*controls.definition*jaw-.030*controls.neck*neck;
        const sx = Math.max(0,Math.min(width-1,Math.round(width*(.5+(x-.5)/zoom*(1-widthBias)))));
        const sy = Math.max(0,Math.min(height-1,Math.round(height*(.49+(y-.49)/zoom+.017*controls.brow*eye))));
        const i = 3*(row*width+column), from = 3*(sy*width+sx);
        const luma = .2126*data[from]+.7152*data[from+1]+.0722*data[from+2];
        const mono = .62*controls.silver*hair;
        const shadows = (controls.hairDensity*10+(controls.hairLength-.5)*11)*hair +
          controls.facialHair*beard*16 + controls.fatigue*eye*17;
        const key = (0.55-x)*(24+30*Math.abs(warm));
        const contrast = 1 + .22*(controls.age-.40)*skin - .10*controls.elasticity*skin + .09*controls.definition*jaw;
        entropy = (Math.imul(entropy,1664525)+1013904223)|0;
        const grain = ((entropy>>>16)/65535-.5)*19*controls.grain;
        for (let channel = 0; channel < 3; channel++) {
          const tone = data[from+channel]*(1-mono)+(luma+20)*mono;
          const balance = [17,3,-18][channel]*warm;
          const complexion = [6,-4,-10][channel]*controls.tan*skin - 13*controls.tan*skin;
          output[i+channel] = clip((tone-128)*contrast+128 + balance+complexion+key+7*controls.hydration*skin-shadows+grain);
        }
      }
    }
    return await sharp(output,{raw:{width,height,channels:3}}).jpeg({quality:89}).toBuffer({resolveWithObject:true});
  } finally {
    data.fill(0);
    output.fill(0);
  }
}
