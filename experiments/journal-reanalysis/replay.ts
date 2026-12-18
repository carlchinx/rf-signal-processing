// XQ Labs Journal, December 2026. Run with Node.js 24 in a terminal.
// node replay.ts /path/to/rf-signal-processing/docs/sparam_viewer-sanitised.html
// Source revision 789b08406fd52d5ae6127e1c78e0fdb3864e381e
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

// Inputs are ordered rows [MHz, S21 dB for units 1, 2, 3 and 4].
export function transmission(rows: number[][], centre: number, width: number): number[] {
  const lo = centre - width / 2, hi = centre + width / 2;
  if (width < 0 || lo < rows[0][0] || hi > rows.at(-1)![0]) throw new RangeError('Outside the sweep');
  const total = [0, 0, 0, 0];
  // Integrate linear power between the measured points, clipping the first and last segments.
  for (let i = 1; i < rows.length; i++) {
    const a = rows[i - 1], b = rows[i];
    const left = Math.max(a[0], lo), right = Math.min(b[0], hi);
    if (left > right || (width && left === right)) continue;
    for (let j = 0; j < 4; j++) {
      const pa = 10 ** (a[j + 1] / 10), pb = 10 ** (b[j + 1] / 10);
      const middle = pa + (pb - pa) * ((left + right) / 2 - a[0]) / (b[0] - a[0]);
      total[j] += width ? middle * (right - left) / width : middle;
    }
    if (!width) break;
  }
  return total.map(value => 10 * Math.log10(value));
}

// Independent shift fit on the published archive. Interpolate S21 in dB to a
// uniform grid. Control: all four unshifted curves. Sensitivity: the other three.
export function register(rows: number[][], start = 3400, end = 4800, excludeSelf = false, radius = 250) {
  if (!Number.isInteger(radius) || radius <= 0 || start >= end) throw new RangeError('Invalid search bounds');
  if (start - radius < rows[0][0] || end + radius > rows.at(-1)![0]) throw new RangeError('Outside the sweep');
  let i = 1;
  const grid = Array.from({ length: end - start + 1 + 2 * radius }, (_, n) => {
    const f = start - radius + n;
    while (rows[i][0] < f) i++;
    const a = rows[i - 1], b = rows[i];
    return [1, 2, 3, 4].map(j => a[j] + (b[j] - a[j]) * (f - a[0]) / (b[0] - a[0]));
  });
  const reference = grid.slice(radius, -radius);
  return [0, 1, 2, 3].map(j => {
    const mean = reference.map(v => {
      const sum = v.reduce((a, b) => a + b);
      return excludeSelf ? (sum - v[j]) / 3 : sum / 4;
    });
    // A positive translation moves the trace to the right.
    const rmse = (shift: number) => Math.sqrt(mean.reduce((sum, m, n) =>
      sum + (grid[n + radius - shift][j] - m) ** 2, 0) / mean.length);
    const before = rmse(0);
    let offset = 0, after = before;
    for (let s = -radius; s <= radius; s++) {
      const error = rmse(s);
      if (error < after) { after = error; offset = s; }
    }
    return { offset, before, after };
  });
}

export function analysis(rows: number[][]) {
  const fits = [[3300, 4900], [3400, 4800], [3500, 4700]].map(([start, end]) => {
    const fit = register(rows, start, end);
    const before = fit.reduce((sum, f) => sum + f.before, 0) / 4;
    const after = fit.reduce((sum, f) => sum + f.after, 0) / 4;
    return { start, end, shifts: fit.map(f => f.offset), before, after, reduction: 100 * (1 - after / before) };
  });
  // Each row contains the centre frequency followed by the four transmission
  // ratios in dB for a tone, a flat 200 MHz band and a flat 600 MHz band.
  const bands = Array.from({ length: 71 }, (_, i) => {
    const centre = 3700 + 10 * i;
    return [centre, ...[0, 200, 600].flatMap(w => transmission(rows, centre, w).map(v => Number(v.toFixed(2))))];
  });
  return { fits, bands };
}

export function parseSweep(html: string) {
  const literal = html.match(/^const DATA = (\[.*\]);\r?$/m);
  if (!literal) throw new Error('Expected the published S-parameter viewer');
  const traces: { data: { f: number; s21: number }[] }[] = JSON.parse(literal[1]);
  if (traces.length !== 4 || traces.some(t => t.data.length !== 614)) throw new Error('Unexpected sweep dimensions');
  const rows = traces[0].data.map(({ f }, i) => [Math.round(f * 1000), ...traces.map(t => {
    if (f !== t.data[i].f || !Number.isFinite(t.data[i].s21)) throw new Error('Invalid sweep');
    return t.data[i].s21;
  })]);
  if (rows.some((row, i) => !Number.isFinite(row[0]) || (i && row[0] <= rows[i - 1][0]))) {
    throw new Error('Non-increasing frequency grid');
  }
  return rows;
}

if (process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url) {
  const rows = parseSweep(readFileSync(process.argv[2], 'utf8'));
  const { fits, bands } = analysis(rows);
  console.table(fits.map(f => ({ ...f, shifts: f.shifts.join(', ') })));
  // A fit on a search boundary can conceal a better translation beyond it.
  console.table([false, true].flatMap(excludeSelf => [250, 500].map(radius => {
    const fit = register(rows, 3400, 4800, excludeSelf, radius);
    const before = fit.reduce((sum, f) => sum + f.before, 0) / 4;
    const after = fit.reduce((sum, f) => sum + f.after, 0) / 4;
    return { reference: excludeSelf ? 'other three' : 'all four', radius,
      shifts: fit.map(f => f.offset).join(', '), before, after, reduction: 100 * (1 - after / before) };
  })));
  console.log('MHz,tone1,tone2,tone3,tone4,200MHz1,200MHz2,200MHz3,200MHz4,600MHz1,600MHz2,600MHz3,600MHz4');
  for (const row of bands) console.log(row.join(','));
}
