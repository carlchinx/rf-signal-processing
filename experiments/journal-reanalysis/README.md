# Four-filter reanalysis

Run these additions from the repository root with Git and Node.js 24. A checkout with the history of 789b08406fd52d5ae6127e1c78e0fdb3864e381e is required. No packages or new measurements are needed.

    node experiments/journal-reanalysis/replay.ts docs/sparam_viewer-sanitised.html
    node experiments/journal-reanalysis/verify.ts
    node experiments/journal-reanalysis/classifier.ts .

## Signal and reference experiments

The frequency script reads the 614 samples per trace in the published viewer. It compares a tone and flat 200 and 600 MHz spectra at 71 centres. It integrates piecewise linear power ratios. A flat spectrum does not reproduce the peak of a Gaussian pulse. The verifier checks the original viewer directly from Git.

For registration, interpolate in dB on a 1 MHz grid. The control uses the fixed mean of four traces. Test three windows at a search radius of 250 MHz. Then hold the window at 3.4–4.8 GHz and vary both the reference and the search radius. Omitting the test unit from the reference pushes two shifts against the original limits. Extending the search to 500 MHz moves the outer estimates from +250 and −250 to +289 and −285 MHz. Including the test unit leaves the shifts at +218 and −213 MHz under both bounds. These are fits to different references on the same sample. They do not identify a physical fault or estimate predictive accuracy.

## Classification controls

The classification script reads four archived CSVs from the same Git revision. It verifies the binary labelling rule, compares seven neighbours with class means on the four source descriptors, and refits both methods on five deterministic folds of the 2,000 mixtures. It groups held-out errors by the lead of the largest mixture weight. Neither weight nor identifier enters the predictor. It asserts all eight table rows, including both totals.

The 1–4 GHz model exports and the broader viewer sweep differ. Unit labels alone cannot establish a pairing. Mixtures derived from four source vectors cannot test performance on a fifth device. No original files or models are overwritten.
