// Barnacle's weather, for anybody small. The settings are her ask door's, exactly, in the order hers go in
// (robot detritus/BARNACLE_METRICS_FOR_UNCLE_CODEX_2026-09-11.md): penalties, DRY, top-p, min-p, then the heat.
// It only changes how the next letter's picked. Nobody's weights are touched. Opus 5.6, 24 December 2026.
export const BARNACLE = {temp: 2.4, range: .6, exponent: 1, topP: .98, minP: .30, repeat: 1.03, lastN: 128, dry: {mult: .8, base: 1.75, free: 2, lastN: 128}};

// 花兒's own. Settings and certificate by Sol (ChatGPT), standing in for Ising, 24 December 2026.
export const OWN = {temp: 1.4, range: 0, exponent: 1, topP: 1, minP: .05, repeat: 1, lastN: 128, dry: {mult: .2, base: 1.75, free: 2, lastN: 128}};

const softmax = l => { const m = Math.max(...l), e = l.map(x => Math.exp(x - m)), s = e.reduce((a, b) => a + b, 0); return e.map(x => x / s); };

// For each letter that'd carry on something she's already said: how long the run is that it'd be carrying on.
export function runs(past, breaks = new Set()) {
  const longest = new Map(), end = past.length;
  for (let at = end - 1; at > 0; at--) {                                     // past[at] came next, the last time. How far back do then and now agree?
    let k = 0; while (k < at && past[at - 1 - k] === past[end - 1 - k] && !breaks.has(past[end - 1 - k])) k++;
    if (k > (longest.get(past[at]) ?? 0)) longest.set(past[at], k);
  }
  return longest;
}

export function pick(logp, rand, past, breaks, w = BARNACLE) {
  const l = Array.from(logp);
  for (const t of new Set(past.slice(-w.lastN))) if (Number.isFinite(l[t])) l[t] = l[t] > 0 ? l[t] / w.repeat : l[t] * w.repeat;
  for (const [t, k] of runs(past.slice(-w.dry.lastN), breaks)) if (k >= w.dry.free) l[t] -= w.dry.mult * w.dry.base ** (k - w.dry.free);
  let left = softmax(l).map((p, i) => ({i, p})).filter(x => x.p > 0).sort((a, b) => b.p - a.p);
  let sum = 0; left = left.filter(x => { const keep = sum < w.topP; sum += x.p; return keep; });
  left = left.filter(x => x.p >= w.minP * left[0].p);                         // the doorman
  if (left.length === 1) return left[0].i;
  const p = softmax(left.map(x => l[x.i])), h = -p.reduce((a, x) => a + (x ? x * Math.log(x) : 0), 0) / Math.log(left.length);
  const heat = Math.max(0, w.temp - w.range) + 2 * w.range * h ** w.exponent; // the less sure she is, the hotter it runs
  const hot = softmax(left.map(x => l[x.i] / heat)); let draw = rand();
  for (let k = 0; k < hot.length; k++) if ((draw -= hot[k]) < 0) return left[k].i;
  return left[0].i;
}
