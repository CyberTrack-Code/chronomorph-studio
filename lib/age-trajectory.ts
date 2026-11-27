export const FIRST_MONTH = 144;
export const ADULT_REMODELING_MONTH = 300;
export const LAST_MONTH = 1020;

export type CurveValue = { value: number; velocity: number };
type Knot = readonly [month: number, value: number];

function checkMonth(month: number) {
  if (!Number.isFinite(month) || month < FIRST_MONTH || month > LAST_MONTH) {
    throw new RangeError("Age is outside the 144–1020 month timeline.");
  }
}

/** Monotone cubic Hermite interpolation. Velocity is expressed per input unit. */
export function monotoneCurve(points: readonly Knot[], flatEnds = false) {
  if (points.length < 2 || points.some(([x, y], i) =>
    !Number.isFinite(x) || !Number.isFinite(y) || (i > 0 && x <= points[i - 1][0])
  )) throw new RangeError("A curve needs finite, strictly ordered knots.");

  const knots = points.map(([x, y]) => ({ x, y }));
  const widths = knots.slice(1).map((knot, i) => knot.x - knots[i].x);
  const secants = knots.slice(1).map((knot, i) => (knot.y - knots[i].y) / widths[i]);
  if (secants.some(value => !Number.isFinite(value))) throw new RangeError("Invalid curve slope.");
  const tangents = knots.map((_, i) => {
    if (i === 0) return flatEnds ? 0 : secants[0];
    if (i === knots.length - 1) return flatEnds ? 0 : secants[i - 1];
    const before = secants[i - 1], after = secants[i];
    if (before === 0 || after === 0 || Math.sign(before) !== Math.sign(after)) return 0;
    const left = 2 * widths[i] + widths[i - 1];
    const right = widths[i] + 2 * widths[i - 1];
    return (left + right) / (left / before + right / after);
  });

  return {
    first: knots[0].x,
    last: knots[knots.length - 1].x,
    evaluate(x: number): CurveValue {
      if (!Number.isFinite(x) || x < knots[0].x || x > knots[knots.length - 1].x) {
        throw new RangeError("Curve input is outside its support.");
      }
      let i = widths.length - 1;
      while (i > 0 && x < knots[i].x) i--;
      const { x: start, y: left } = knots[i];
      const right = knots[i + 1].y;
      const h = widths[i];
      const u = (x - start) / h;
      const delta = right - left;
      const a = tangents[i] * h - delta;
      const b = delta - tangents[i + 1] * h;
      return {
        value: u === 1 ? right : left + u * (delta + (1 - u) * (a * (1 - u) + b * u)),
        velocity: (delta + a * (1 - u) * (1 - 3 * u) + b * u * (2 - 3 * u)) / h
      };
    }
  };
}

const months = [FIRST_MONTH, ADULT_REMODELING_MONTH, 540, 780, LAST_MONTH];
const channels = ["jaw", "wrinkle", "gray"] as const;
export type AgeChannel = typeof channels[number];
export type AgeFields = Record<AgeChannel, number>;
const authored: Record<AgeChannel, number[]> = {
  jaw: [-0.28, 0, 0.08, 0.04, 0],
  wrinkle: [-0.10, 0, 0.16, 0.38, 0.55],
  gray: [-0.04, 0, 0.12, 0.40, 0.65],
};
const curves = {
  jaw: monotoneCurve(months.map((month, i) => [month, authored.jaw[i]])),
  wrinkle: monotoneCurve(months.map((month, i) => [month, authored.wrinkle[i]])),
  gray: monotoneCurve(months.map((month, i) => [month, authored.gray[i]])),
};

function meanOverAge(curve: ReturnType<typeof monotoneCurve>, interval: AgeInterval) {
  if (interval.earliest === interval.latest) return curve.evaluate(interval.earliest).value;
  const boundaries = [interval.earliest,
    ...months.filter(month => interval.earliest < month && month < interval.latest), interval.latest];
  let integral = 0;
  for (let i = 1; i < boundaries.length; i++) {
    const a = boundaries[i - 1], b = boundaries[i];
    integral += (b - a) * (curve.evaluate(a).value + 4 * curve.evaluate((a + b) / 2).value + curve.evaluate(b).value) / 6;
  }
  return integral / (interval.latest - interval.earliest);
}

type AgeInterval = { earliest: number; latest: number };
export type PortraitObservation = {
  interval: AgeInterval;
  scale: { id: string; ratio: number } | null;
  quality: number;
  measurements: AgeFields;
};

function center({ earliest, latest }: AgeInterval) {
  checkMonth(earliest);
  checkMonth(latest);
  if (latest < earliest) throw new RangeError("Age interval is reversed.");
  return (earliest + latest) / 2;
}

function intersects(a: AgeInterval, b: AgeInterval) {
  return a.earliest <= b.latest && b.earliest <= a.latest;
}

function join(a: AgeInterval, b: AgeInterval): AgeInterval {
  return { earliest: Math.min(a.earliest, b.earliest), latest: Math.max(a.latest, b.latest) };
}

function measurement(visit: PortraitObservation, channel: AgeChannel) {
  return visit.measurements[channel] * (channel === "jaw" ? (visit.scale?.ratio ?? 1) : 1);
}

/** Build visual deltas. This does not convert optical observations into a biological forecast. */
export function compileAgeTrajectory({
  referenceMonth, source, history = [], breaks = [],
}: {
  referenceMonth: number;
  source?: PortraitObservation;
  history?: readonly PortraitObservation[];
  breaks?: readonly AgeInterval[];
}) {
  checkMonth(referenceMonth);
  for (const event of breaks) center(event);
  const visited = [...history, ...(source ? [source] : [])];
  for (const visit of visited) {
    center(visit.interval);
    if (!Number.isFinite(visit.quality) || visit.quality < 0 || visit.quality > 1 ||
        (visit.scale && (!visit.scale.id || !Number.isFinite(visit.scale.ratio) || visit.scale.ratio <= 0)) ||
        channels.some(channel => !Number.isFinite(measurement(visit, channel)) ||
          Math.abs(measurement(visit, channel)) > 1)) {
      throw new RangeError("Invalid optical observations or quality.");
    }
  }
  if (source && (referenceMonth < source.interval.earliest || referenceMonth > source.interval.latest)) {
    throw new RangeError("The named reference month must belong to the source interval.");
  }
  const ordered = visited.slice().sort((a, b) => center(a.interval) - center(b.interval));
  const ambiguous = ordered.some((visit, i) => i > 0 && intersects(visit.interval, ordered[i - 1].interval));
  const comparable = source?.scale && source.quality > 0 && !ambiguous ? history.filter(visit =>
    visit.quality > 0 && visit.scale?.id === source.scale?.id &&
    visit.interval.latest < source.interval.earliest &&
    breaks.every(event => !intersects(event, join(visit.interval, source.interval)))
  ) : [];
  const prior = channels.map(channel => curves[channel].evaluate(referenceMonth).value);

  const corrections = channels.map((channel, index) => {
    if (!source || comparable.length === 0) return undefined;
    const historyKnots: Knot[] = comparable.map(visit => {
      const month = center(visit.interval);
      const observed = measurement(visit, channel) - measurement(source, channel);
      const illustration = meanOverAge(curves[channel], visit.interval) - meanOverAge(curves[channel], source.interval);
      const ageUncertainty = (visit.interval.latest - visit.interval.earliest) +
        (source.interval.latest - source.interval.earliest);
      const weight = visit.quality * source.quality / (1 + ageUncertainty / 12);
      return [month, weight * (observed - illustration)];
    });
    historyKnots.sort(([a], [b]) => a - b);
    const earliest = historyKnots[0][0];
    let left = FIRST_MONTH;
    for (const event of breaks) {
      if (event.latest < earliest) left = Math.max(left, event.latest);
    }
    if (earliest > left) historyKnots.unshift([left, 0]);
    historyKnots.push([referenceMonth, 0]);
    return monotoneCurve(historyKnots, true);
  });

  return {
    referenceMonth,
    mode: ambiguous ? "overlap-illustration" : comparable.length ? "conditioned-illustration" : "illustration",
    evaluate(targetMonth: number, edits?: AgeFields) {
      checkMonth(targetMonth);
      const fields = {} as Record<AgeChannel, CurveValue>;
      for (const [index, channel] of channels.entries()) {
        const edit = edits?.[channel] ?? 0;
        if (!Number.isInteger(edit) || Math.abs(edit) > 1000) throw new RangeError("Edit ticks must be signed integers.");
        const authoredValue = curves[channel].evaluate(targetMonth);
        const correction = corrections[index];
        const residual = correction && targetMonth >= correction.first && targetMonth <= correction.last
          ? correction.evaluate(targetMonth) : { value: 0, velocity: 0 };
        const artist = edit / 1000;
        const amount = authoredValue.value - prior[index] + residual.value;
        const overflow = Math.max(0, Math.abs(amount) - .8);
        const bounded = overflow > 0 ? Math.sign(amount) * (.8 + .2 * Math.tanh(overflow * 5)) : amount;
        const blend = 1 - Math.abs(artist);
        fields[channel] = {
          value: targetMonth === referenceMonth ? artist : artist + blend * bounded,
          velocity: blend * (authoredValue.velocity + residual.velocity) / Math.cosh(overflow * 5) ** 2,
        };
      }
      return {
        fields,
        exactSource: targetMonth === referenceMonth && channels.every(channel => !edits?.[channel]),
        regime: targetMonth < referenceMonth ? "reverse" :
          targetMonth < ADULT_REMODELING_MONTH ? "growth" : "remodeling",
      };
    },
  };
}

export type SitarParameters = { sizeCm: number; timingMonths: number; logSpeed: number };
type StatureCurve = ReturnType<typeof monotoneCurve>;

export function sitarStature(reference: StatureCurve, month: number, parameters: SitarParameters) {
  checkMonth(month);
  const { sizeCm, timingMonths, logSpeed } = parameters;
  const speed = Math.exp(logSpeed);
  if (![sizeCm, timingMonths, speed].every(Number.isFinite) || speed <= 0) {
    throw new RangeError("Invalid SITAR effects.");
  }
  const result = reference.evaluate((month - timingMonths) * speed);
  return { heightCm: sizeCm + result.value, velocityCmPerMonth: speed * result.velocity };
}

export function sitarPeakMonth(referencePeak: number, parameters: SitarParameters) {
  if (![referencePeak, parameters.timingMonths, parameters.logSpeed].every(Number.isFinite)) {
    throw new RangeError("Invalid SITAR peak parameters.");
  }
  const month = parameters.timingMonths + Math.exp(-parameters.logSpeed) * referencePeak;
  checkMonth(month);
  return month;
}

type AgeFrame = ReturnType<ReturnType<typeof compileAgeTrajectory>["evaluate"]>;

export function renderAgeFrame<Frame>({
  canonical, trajectory, hasOtherEdits, render,
}: {
  canonical: Frame;
  trajectory: AgeFrame;
  hasOtherEdits: boolean;
  render: (fields: AgeFrame["fields"]) => Frame;
}) {
  return trajectory.exactSource && !hasOtherEdits ? canonical : render(trajectory.fields);
}

export type StatureObservation = { month: number; heightCm: number; errorCm: number };

/** Estimate the three effects jointly against an externally supplied reference curve. */
export function fitSitar(reference: StatureCurve, observations: readonly StatureObservation[]) {
  if (observations.length > 128 || observations.some(record =>
    !Number.isFinite(record.heightCm) || record.heightCm < 60 || record.heightCm > 250 ||
    !Number.isFinite(record.errorCm) || record.errorCm < .1 || record.errorCm > 10
  )) throw new RangeError("Invalid serial stature measurements.");
  for (const record of observations) checkMonth(record.month);
  const samples = [...observations].sort((a, b) => a.month - b.month);
  if (new Set(samples.map(item => item.month)).size < 5 || samples.at(-1)!.month - samples[0].month < 24) return null;

  const weights = samples.map(item => 1 / item.errorCm ** 2);
  const total = weights.reduce((sum, weight) => sum + weight, 0);
  const mean = (values: number[]) => values.reduce((sum, value, i) => sum + weights[i] * value, 0) / total;
  function profile(timingMonths: number, logSpeed: number) {
    if (Math.abs(timingMonths) > 36 || Math.abs(logSpeed) > .25) return null;
    const speed = Math.exp(logSpeed);
    const ages = samples.map(item => (item.month - timingMonths) * speed);
    if (ages.some(age => age < reference.first || age > reference.last)) return null;
    const curve = ages.map(age => reference.evaluate(age));
    const residual = samples.map((item, i) => item.heightCm - curve[i].value);
    const sizeCm = mean(residual);
    const centered = residual.map(value => value - sizeCm);
    return {
      timingMonths, logSpeed, sizeCm, curve, ages,
      residual: centered,
      error: mean(centered.map(value => value ** 2)),
    };
  }
  type Candidate = NonNullable<ReturnType<typeof profile>>;
  function derivatives(candidate: Candidate) {
    const timing = candidate.curve.map(item => -Math.exp(candidate.logSpeed) * item.velocity);
    const speed = candidate.curve.map((item, i) => candidate.ages[i] * item.velocity);
    const tm = mean(timing), sm = mean(speed);
    const t = timing.map(item => item - tm), s = speed.map(item => item - sm);
    const tt = mean(t.map(item => item ** 2)), ss = mean(s.map(item => item ** 2));
    const ts = mean(t.map((item, i) => item * s[i]));
    return { t, s, tm, sm, tt, ss, ts, det: tt * ss - ts ** 2 };
  }
  function refine(initial: Candidate) {
    let current = initial;
    for (let iteration = 0; iteration < 50 && current.error > 1e-22; iteration++) {
      const { t, s, tt, ss, ts, det } = derivatives(current);
      if (tt < 1e-12 || ss < 1e-12 || det < 1e-10 * tt * ss) break;
      const tr = mean(t.map((value, i) => value * current.residual[i]));
      const sr = mean(s.map((value, i) => value * current.residual[i]));
      const dt = (ss * tr - ts * sr) / det;
      const ds = (tt * sr - ts * tr) / det;
      const previous = current;
      for (let step = 1; step >= 1 / 4096; step /= 2) {
        const trial = profile(previous.timingMonths + step * dt, previous.logSpeed + step * ds);
        if (trial && trial.error < previous.error) {
          current = trial;
          break;
        }
      }
      if (current === previous) break;
    }
    return current;
  }
  const candidates: Candidate[] = [];
  for (let timing = -36; timing <= 36; timing += 4) {
    for (let logTick = -10; logTick <= 10; logTick++) {
      const candidate = profile(timing, logTick / 40);
      if (candidate) candidates.push(candidate);
    }
  }
  const best = candidates.sort((a, b) => a.error - b.error).slice(0, 12)
    .map(refine).sort((a, b) => a.error - b.error)[0];
  if (!best || Math.abs(best.timingMonths) >= 36 - 1e-5 || Math.abs(best.logSpeed) >= .25 - 1e-6 ||
      best.ages.some(age => age <= reference.first + 1e-5 || age >= reference.last - 1e-5)) return null;
  // Remove the size direction before checking timing/speed identifiability.
  const { tm, sm, tt, ss, ts, det } = derivatives(best);
  if (tt < 1e-8 || ss < 1e-8 || det < .001 * tt * ss) return null;
  const varTiming = ss / (total * det), varSpeed = tt / (total * det), timeSpeed = -ts / (total * det);
  const sizeTiming = -tm * varTiming - sm * timeSpeed;
  const sizeSpeed = -tm * timeSpeed - sm * varSpeed;
  const varSize = 1 / total - tm * sizeTiming - sm * sizeSpeed;
  return {
    parameters: { timingMonths: best.timingMonths, logSpeed: best.logSpeed, sizeCm: best.sizeCm },
    weightedRmsCm: Math.sqrt(best.error),
    // Local conditional covariance around this fit. The supplied reference is fixed.
    covariance: [[varSize, sizeTiming, sizeSpeed], [sizeTiming, varTiming, timeSpeed], [sizeSpeed, timeSpeed, varSpeed]],
  };
}

export function sitarHeightUncertainty(reference: StatureCurve, month: number, fit: NonNullable<ReturnType<typeof fitSitar>>) {
  const result = sitarStature(reference, month, fit.parameters);
  const age = (month - fit.parameters.timingMonths) * Math.exp(fit.parameters.logSpeed);
  const gradient = [1, -result.velocityCmPerMonth, age * reference.evaluate(age).velocity];
  const variance = gradient.reduce((sum, a, i) => sum +
    gradient.reduce((subtotal, b, j) => subtotal + a * fit.covariance[i][j] * b, 0), 0);
  if (!Number.isFinite(variance) || variance < 0) throw new RangeError("Invalid SITAR height uncertainty.");
  return { ...result, heightStandardErrorCm: Math.sqrt(variance) };
}
