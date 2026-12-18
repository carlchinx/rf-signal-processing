// Node.js 24. Read the unmodified dashboard at the original commit.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { analysis, parseSweep, register } from './replay.ts';

const html = execFileSync('git', ['show', '789b08406fd52d5ae6127e1c78e0fdb3864e381e:docs/sparam_viewer-sanitised.html'], {encoding: 'utf8'});
const rows = parseSweep(html);
const { fits, bands } = analysis(rows);
assert.deepEqual(fits.map(f => f.reduction.toFixed(1)), ['62.0', '60.6', '58.0']);
assert.equal(bands.length, 71);
assert.deepEqual(bands[30].slice(9), [-1.41, -.76, -2.09, -3.51]);
assert.deepEqual(bands[60].slice(9), [-4.68, -3.04, -1.47, -.73]);
for (const [peers, radius, expected, percent] of [
  [false, 250, [218, 88, -75, -213], '60.6'],
  [false, 500, [218, 88, -75, -213], '60.6'],
  [true, 250, [250, 129, -111, -250], '68.5'],
  [true, 500, [289, 129, -111, -285], '71.5'],
] as const) {
  const fit = register(rows, 3400, 4800, peers, radius);
  assert.deepEqual(fit.map(f => f.offset), expected);
  const total = (key: 'before' | 'after') => fit.reduce((sum, f) => sum + f[key], 0);
  assert.equal((100 * (1 - total('after') / total('before'))).toFixed(1), percent);
}
console.log('Verified the 71 centres, two band comparisons, three windows and four reference/search settings.');
