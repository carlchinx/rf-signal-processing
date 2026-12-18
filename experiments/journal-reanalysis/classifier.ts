// node classifier.ts <rf-signal-processing checkout> (requires Git and Node.js 24)
// Recheck the published dominant-unit task on exported descriptors, without raw S2P
// files, then test how much the result depends on the separation of blend weights.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { resolve } from 'node:path';

const revision = '789b08406fd52d5ae6127e1c78e0fdb3864e381e';
if (!process.argv[2]) throw Error('Supply the rf-signal-processing checkout path');
const repo = resolve(process.argv[2]);
const results = 'pipeline/synthetic_data/results/';
const descriptors = 'pipeline/outputs/s2p_tda_rtx4070/ml/';
const units = [1, 2, 3, 4];

// The four pinned CSVs have plain unquoted cells. No source rows leave this process.
function table(path: string) {
  const csv = execFileSync('git', ['-C', repo, 'show', revision + ':' + path],
    { encoding: 'utf8', maxBuffer: 8 * 1024 * 1024 });
  assert(!csv.includes('"'));
  const [first, ...lines] = csv.trimEnd().split(/\r?\n/);
  const header = first.split(',');
  assert.equal(new Set(header).size, header.length);
  return lines.map(line => {
    const cells = line.split(',');
    assert.equal(cells.length, header.length);
    return Object.fromEntries(header.map((key, i) => [key, cells[i]]));
  });
}
function numeric(value: string) {
  assert(value.trim() && Number.isFinite(Number(value)));
  return Number(value);
}

const synthetic = table(results + 'synthetic_features.csv');
const reported = table(results + 'results_lro_classification.csv');
assert.equal(synthetic.length, 2000);
for (const row of synthetic) {
  assert.equal(numeric(row.cluster), Number(numeric(row.s21_max_db) >= -2));
}
console.log('Binary labels reproduced by the peak threshold:', synthetic.length);
const labels = synthetic.map(row => numeric(row.dominant_unit));
const gaps = synthetic.map((row, i) => {
  assert.equal(row.sample_type, 'synthetic');
  // Weights are published to four decimals. Only use them to verify labels
  // and to group errors after prediction, never as classifier features.
  const weights = units.map(u => Math.round(10000 * numeric(row['blend_w' + u])));
  const sorted = weights.toSorted((a, b) => b - a);
  assert(sorted[0] > sorted[1] && weights[labels[i] - 1] === sorted[0]);
  return sorted[0] - sorted[1];
});

type Point = { x: number[]; label: number };
function mean(rows: Point[]) {
  return rows[0].x.map((_, j) => rows.reduce((sum, row) => sum + row.x[j], 0) / rows.length);
}
function distanceSquared(a: number[], b: number[]) {
  let sum = 0;
  for (let j = 0; j < a.length; j++) sum += (a[j] - b[j]) ** 2;
  return sum;
}

function fit(training: Point[]) {
  // StandardScaler semantics from compare_models.py. Centre before summation
  // to preserve constant columns, and divide by the population deviation.
  const shifted = training.map(row => ({
    ...row, x: row.x.map((v, j) => v - training[0].x[j]),
  }));
  const offset = mean(shifted);
  const scale = offset.map((m, j) =>
    Math.sqrt(shifted.reduce((sum, r) => sum + (r.x[j] - m) ** 2, 0) / shifted.length) || 1);
  const standardise = (x: number[]) => x.map((v, j) => (v - training[0].x[j] - offset[j]) / scale[j]);
  const train = training.map(r => ({ ...r, x: standardise(r.x) }));
  const centres = units.map(u => mean(train.filter(r => r.label === u)));
  return (input: number[]) => {
    const x = standardise(input);
    const nearest = train.map(r => ({ label: r.label, distance: distanceSquared(x, r.x) }))
      .sort((a, b) => a.distance - b.distance).slice(0, 7);
    const votes = units.map(u => nearest.filter(r => r.label === u).length);
    // Uniform votes. Lowest unit number wins a tie, as in scikit-learn.
    const knn = votes.indexOf(Math.max(...votes)) + 1;
    const distances = centres.map(c => distanceSquared(x, c));
    return { knn, votes, centroid: distances.indexOf(Math.min(...distances)) + 1 };
  };
}

for (const [layer, prefix, dimensions, filename] of [
  ['tda', 'topology_feature_', 74, 'topology_inverse_features.csv'],
  ['ae', 'ae_', 64, 'autoencoder_unit_descriptors.csv'],
] as const) {
  const source = table(descriptors + filename);
  assert.deepEqual(source.map(r => r.unit), units.map(u => 'Unit ' + u));
  const keys = Array.from({ length: dimensions }, (_, j) => prefix + j);
  assert.deepEqual(Object.keys(synthetic[0]).filter(k => k.startsWith(prefix)), keys);
  const vector = (row: Record<string, string>) => keys.map(k => numeric(row[k]));
  const samples = synthetic.map((row, i) => ({ x: vector(row), label: labels[i] }));
  const predict = fit(samples);
  const predictions = source.map(r => predict(vector(r)));
  const match = reported.filter(r => r.model === 'k-NN (k=7)' && r.feature_layer === layer &&
    r.task === 'dominant_unit_4class');
  assert.equal(match.length, 1);
  const correct = predictions.filter((p, i) => p.knn === units[i]).length;
  assert.equal(correct / source.length, numeric(match[0].accuracy));
  console.log(layer, dimensions, 'features. Four source units', {
    reportedAccuracy: numeric(match[0].accuracy), correct,
    predicted: predictions.map(p => p.knn),
    votesForTrueClass: predictions.map((p, i) => p.votes[i]),
    nearestCentroidCorrect: predictions.filter((p, i) => p.centroid === units[i]).length,
  });

  // Additional experiment with new folds, distinct from the paper's shuffled CV.
  // Every fifth row is held out in turn. Both methods refit on the other 1,600.
  const bins = ['<5 pp', '5 to <20 pp', '≥20 pp', 'all'].map(gap =>
    ({ gap, tested: 0, knnCorrect: 0, centroidCorrect: 0 }));
  for (let fold = 0; fold < 5; fold++) {
    const classify = fit(samples.filter((_, i) => i % 5 !== fold));
    for (let i = fold; i < samples.length; i += 5) {
      const { knn, centroid } = classify(samples[i].x);
      for (const bin of [bins[gaps[i] < 500 ? 0 : gaps[i] < 2000 ? 1 : 2], bins[3]]) {
        bin.tested++;
        if (knn === labels[i]) bin.knnCorrect++;
        if (centroid === labels[i]) bin.centroidCorrect++;
      }
    }
  }
  assert.equal(bins[3].tested, synthetic.length);
  assert.deepEqual(bins.map(b => [b.tested, b.knnCorrect, b.centroidCorrect]), layer === 'tda'
    ? [[415, 317, 316], [904, 901, 903], [681, 681, 681], [2000, 1899, 1900]]
    : [[415, 303, 274], [904, 897, 872], [681, 681, 681], [2000, 1881, 1827]]);
  console.log('Held-out blends by gap between the two largest weights (percentage points)');
  console.table(bins);
}
