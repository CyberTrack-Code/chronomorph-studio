const nodes = [.1834346424956498, .5255324099163290, .7966664774136267, .9602898564975363];
const weights = [.3626837833783620, .3137066458778873, .2223810344533745, .1012285362903763];

function integrate(begin: number, end: number, step: number, sample: (time: number, weight: number) => void) {
  const sections = Math.ceil((end - begin) / step);
  const radius = (end - begin) / (2 * sections);
  for (let i = 0; i < sections; i++) {
    const midpoint = begin + (2 * i + 1) * radius;
    for (const [j, node] of nodes.entries()) {
      sample(midpoint - radius * node, radius * weights[j]);
      sample(midpoint + radius * node, radius * weights[j]);
    }
  }
}

/** State order is [levels, rates]. Duration, damping times and rates use years. */
export function dampedRateTransition(years: number, tau: readonly number[], diffusion: readonly (readonly number[])[]) {
  const channels = tau.length;
  const size = 2 * channels;
  const noise = diffusion[0]?.length ?? 0;
  if (!Number.isFinite(years) || years < 0 || years > 73 || channels === 0 || channels > 32 ||
      diffusion.length !== size || noise > size ||
      tau.some(value => !Number.isFinite(value) || value < 1 / 365 || value > 1000) ||
      diffusion.some(row => row.length !== noise || row.some(value => !Number.isFinite(value) || Math.abs(value) > 1e6))) {
    throw new RangeError("Invalid damped-rate transition.");
  }
  const decay = tau.map(value => Math.exp(-years / value));
  const integrated = tau.map(value => -value * Math.expm1(-years / value));
  const covariance = Array.from({ length: size }, () => Array<number>(size).fill(0));
  if (years === 0 || noise === 0) return { decay, integrated, covariance };

  // The kernel is an outer product at each quadrature point. Positive weights
  // preserve positive semidefiniteness even when the diffusion is rank-deficient.
  const boundaries = new Set([0, years]);
  for (const time of tau) {
    for (const multiplier of [.25, .5, 1, 2, 4, 8, 16, 24, 32, 40]) {
      const boundary = time * multiplier;
      if (boundary < years) boundaries.add(boundary);
    }
  }
  const edges = [...boundaries].sort((a, b) => a - b);
  const kernel = Array.from({ length: size }, () => Array<number>(noise).fill(0));
  function accumulate(elapsed: number, weight: number) {
    for (const [i, time] of tau.entries()) {
      const decay = Math.exp(-elapsed / time);
      const integrated = -time * Math.expm1(-elapsed / time);
      for (let j = 0; j < noise; j++) {
        kernel[i][j] = diffusion[i][j] + integrated * diffusion[i + channels][j];
        kernel[i + channels][j] = decay * diffusion[i + channels][j];
      }
    }
    for (let row = 0; row < size; row++) {
      for (let col = 0; col <= row; col++) {
        let value = 0;
        for (let k = 0; k < noise; k++) value += kernel[row][k] * kernel[col][k];
        covariance[row][col] += weight * value;
      }
    }
  }
  for (let i = 1; i < edges.length; i++) {
    const radius = (edges[i] - edges[i - 1]) / 2;
    const midpoint = edges[i - 1] + radius;
    for (const [j, node] of nodes.entries()) {
      accumulate(midpoint - radius * node, radius * weights[j]);
      accumulate(midpoint + radius * node, radius * weights[j]);
    }
  }
  for (let row = 0; row < size; row++) {
    for (let col = 0; col < row; col++) covariance[col][row] = covariance[row][col];
  }
  return { decay, integrated, covariance };
}

const softplus = (x: number) => Math.max(x, 0) + Math.log1p(Math.exp(-Math.abs(x)));

export function maturityRateTransition(begin: number, end: number, {
  midpoint, width, growthTau, adultTau,
}: {
  midpoint: number; width: number; growthTau: readonly number[]; adultTau: readonly number[];
}, diffusion: readonly (readonly number[])[]) {
  const channels = growthTau.length;
  const dimensions = channels * 2;
  if (![begin, end, midpoint, width].every(Number.isFinite) ||
      begin < 12 || end > 85 || begin > end || midpoint < 12 || midpoint > 85 || width < .25 || width > 25 ||
      channels > 8 || adultTau.length !== channels ||
      [...growthTau, ...adultTau].some(value => !Number.isFinite(value) || value < .25 || value > 1000)) {
    throw new RangeError("Maturity transition is outside its supported integration domain.");
  }
  const zero = dampedRateTransition(0, growthTau, diffusion);
  if (begin === end) return zero;
  if (growthTau.every((value, i) => value === adultTau[i])) {
    return dampedRateTransition(end - begin, growthTau, diffusion);
  }
  const step = Math.min(.5, width, ...growthTau, ...adultTau);
  function decayAt(i: number, a: number, b: number) {
    const growthYears = width * (softplus((midpoint - a) / width) - softplus((midpoint - b) / width));
    return Math.exp(-growthYears / growthTau[i] - (b - a - growthYears) / adultTau[i]);
  }
  function levelAt(i: number, a: number, b: number) {
    let level = 0;
    integrate(a, b, step, (time, weight) => { level += weight * decayAt(i, a, time); });
    return level;
  }
  const decay = growthTau.map((_, i) => decayAt(i, begin, end));
  const integrated = growthTau.map((_, i) => levelAt(i, begin, end));
  const { covariance } = zero;
  if (diffusion[0].length === 0) return { decay, integrated, covariance };
  integrate(begin, end, step, (time, weight) => {
    const levels = growthTau.map((_, i) => levelAt(i, time, end));
    const rates = growthTau.map((_, i) => decayAt(i, time, end));
    const kernel = diffusion.map((row, i) => i < channels
      ? row.map((value, j) => value + levels[i] * diffusion[i + channels][j])
      : row.map(value => value * rates[i - channels]));
    for (let i = 0; i < dimensions; i++) {
      for (let j = 0; j <= i; j++) {
        covariance[i][j] += weight * kernel[i].reduce((sum, value, k) => sum + value * kernel[j][k], 0);
      }
    }
  });
  for (let i = 0; i < dimensions; i++) {
    for (let j = 0; j < i; j++) covariance[j][i] = covariance[i][j];
  }
  return { decay, integrated, covariance };
}

type Matrix = readonly (readonly number[])[];

function factor(matrix: Matrix, allowSingular = false) {
  const scale = Math.max(...matrix.map((row, i) => Math.abs(row[i])));
  const tolerance = Math.max(Number.MIN_VALUE, scale * 1e-12);
  const lower = matrix.map(row => row.map(() => 0));
  for (const [i, row] of matrix.entries()) {
    for (let j = 0; j <= i; j++) {
      if (Math.abs(row[j] - matrix[j][i]) > tolerance) throw new RangeError("Asymmetric covariance.");
      let residual = row[j];
      for (let k = 0; k < j; k++) residual -= lower[i][k] * lower[j][k];
      if (i === j) {
        if (residual < -tolerance || (!allowSingular && residual <= tolerance)) {
          throw new RangeError("Covariance fails its conditioning guard.");
        }
        lower[i][i] = residual > tolerance ? Math.sqrt(residual) : 0;
      } else if (lower[j][j] > 0) lower[i][j] = residual / lower[j][j];
      else if (Math.abs(residual) > tolerance) throw new RangeError("Covariance is not positive semidefinite.");
    }
  }
  return lower;
}

/** Condition an earlier marginal on a later state using their forward-formed joint prior. */
export function reverseGaussianBridge({
  earlierMean, laterMean, earlierCovariance, laterCovariance, crossCovariance, observedLater,
}: {
  earlierMean: readonly number[]; laterMean: readonly number[];
  earlierCovariance: Matrix; laterCovariance: Matrix; crossCovariance: Matrix;
  observedLater: readonly number[];
}) {
  const earlier = earlierMean.length, later = laterMean.length;
  const finite = (vector: readonly number[]) => vector.every(value => Number.isFinite(value) && Math.abs(value) <= 1e80);
  const matrixOf = (matrix: Matrix, rows: number, columns: number) =>
    matrix.length === rows && matrix.every(row => row.length === columns && finite(row));
  if (!earlier || !later || Math.max(earlier, later) > 64 || observedLater.length !== later ||
      ![earlierMean, laterMean, observedLater].every(finite) ||
      !matrixOf(earlierCovariance, earlier, earlier) || !matrixOf(laterCovariance, later, later) ||
      !matrixOf(crossCovariance, earlier, later)) {
    throw new RangeError("Invalid joint Gaussian bridge.");
  }
  const lower = factor(laterCovariance);
  function whiten(values: readonly number[]) {
    const result: number[] = [];
    for (const [i, value] of values.entries()) {
      const projection = result.reduce((sum, item, j) => sum + lower[i][j] * item, 0);
      result.push((value - projection) / lower[i][i]);
    }
    return result;
  }
  const innovation = whiten(observedLater.map((value, i) => value - laterMean[i]));
  const whitenedCross = crossCovariance.map(whiten);
  const dot = (a: readonly number[], b: readonly number[]) => a.reduce((sum, value, i) => sum + value * b[i], 0);
  const mean = earlierMean.map((value, i) => value + dot(whitenedCross[i], innovation));
  const covariance = earlierCovariance.map((row, i) =>
    row.map((_, j) => (row[j] + earlierCovariance[j][i]) / 2 - dot(whitenedCross[i], whitenedCross[j])));
  factor(earlierCovariance, true);
  if (!finite(mean) || covariance.some(row => !finite(row))) throw new RangeError("Gaussian bridge cast is unstable.");
  factor(covariance, true);
  return { mean, covariance };
}
