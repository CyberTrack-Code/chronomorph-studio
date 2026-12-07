export default function modeSwitchAudit() {
  const measure = element => {
    const bounds = element.getBoundingClientRect();
    return { left: bounds.left, right: bounds.right, top: bounds.top, bottom: bounds.bottom };
  };
  const header = measure(document.querySelector(".topbar"));
  const mode = document.querySelector(".tier-switch");
  const bounds = measure(mode);
  const options = [...mode.querySelectorAll("button")].map(option => {
    const button = measure(option);
    const range = document.createRange();
    range.selectNodeContents(option);
    const text = range.getBoundingClientRect();
    return { button, textClearance: Math.min(text.left - button.left, button.right - text.right) };
  });
  const [left, right] = options.map(option => option.button);
  const gap = right.left - left.right;
  const inset = Math.min(bounds.left - header.left, header.right - bounds.right);
  const overlap = gap < 0 && Math.max(left.top, right.top) < Math.min(left.bottom, right.bottom);

  const colors = value => [...value.matchAll(/rgb\((\d+),\s*(\d+),\s*(\d+)\)/g)]
    .map(match => match.slice(1).map(Number));
  const luma = rgb => rgb.map(value => {
    const channel = value / 255;
    return channel <= 0.04045 ? channel / 12.92 : ((channel + 0.055) / 1.055) ** 2.4;
  }).reduce((sum, channel, index) => sum + channel * [0.2126, 0.7152, 0.0722][index], 0);
  const ink = colors(getComputedStyle(mode.querySelector('[aria-pressed="true"]')).color)[0];
  const endpoints = colors(getComputedStyle(mode, "::before").backgroundImage);
  const contrast = endpoints.map(color => {
    const lum = [luma(ink), luma(color)].sort((a, b) => a - b);
    return (lum[1] + 0.05) / (lum[0] + 0.05);
  }).sort((a, b) => a - b);
  const environment = document.querySelector(".environment-fields");
  const scenario = environment && [...environment.querySelectorAll("select, input, button")]
    .filter(control => control.checkVisibility()).map(measure);
  const scenarioOverlap = !!scenario?.some((first, i) => scenario.slice(i + 1).some(second =>
    Math.max(first.left, second.left) < Math.min(first.right, second.right) &&
    Math.max(first.top, second.top) < Math.min(first.bottom, second.bottom)));
  const scenarioInBounds = scenario?.every(control => control.left >= 0 && control.right <= innerWidth) ?? true;
  const preview = document.querySelector('canvas[aria-label="WebGL2 portrait illustration"]');
  return { viewport: [innerWidth, innerHeight], options, gap, inset, overlap, contrast,
    scenarioControls: scenario?.length ?? 0, scenarioOverlap, scenarioInBounds,
    editableWebGlMounted: !!preview?.checkVisibility() && preview.width >= 128 && preview.height >= 128 };
}
