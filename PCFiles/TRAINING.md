# Gesture training

Use Python 3.11+ from the repository root. Install a PyTorch build suitable
for your GPU, then the remaining requirements.

```bash
python -m pip install -r PCFiles/training-requirements.txt
python PCFiles/prepareTrainingMixture.py
python PCFiles/trainGeometryClassifier.py --device auto
```

Preparation downloads the exact tested processed A and S pools from the
versioned GitHub release `gesture-training-data-v1`, checks SHA-256,
and builds the source-tagged mixture under `.build/`. Large data archives
are not committed to Git. Existing directories are retained; use a new
output directory to rebuild the mixture. The release includes processed
Q6/Q12 windows and provenance, not the generated raw archives. To rebuild
raw archives and rerun the novelty audit from original data on Linux:

```bash
python PCFiles/prepareTrainingMixture.py --regenerate --jobs 8
```

Run regeneration with no existing generated pool directories. Numerical
library/platform differences may change generated samples; use the release
for the exact tested pools. O = original measured recording, A = transformed
original training recording, S = new population-generated motion with no
individual parent. The full A pool contains 4,000 recordings, the pure S
pool 7,000; the active view uses 475 clean O, 2,000 A and 7,000 S. Each
batch of 128 contains 6 O, 96 A, 26 S. The 299 original validation recordings
are unchanged. Reconstructed/flagged originals are excluded from training.
Generated data are never used for validation. The novelty audit found zero
exact duplicates or empirical near-copy threshold violations in the selected S.

## Selected compact geometric CNN

`models/geometry_classifier.npz` contains the selected floating-point
spatial CNN (1,093 parameters, 6,096 conventional MACs per inference),
channel scaler and class ordering. Seed 6 achieved 897/897 original
validation predictions. It confirmed all 108 expected gestures
(36 physical gestures × 3 filter modes), with exactly three target
class entries per recording/mode and no confirmed wrong geometric
classes. The minimum longest consecutive correct run was 34 predictions.
The six common seeds improved from 99.59% to 99.68% isolated validation
accuracy, from 646/648 to 648/648 detections at a 20-prediction
confirmation threshold, and from 5 to 30 predictions in the shortest
correct run. These are repeatedly used validation/calibration recordings,
not an independent test.

The input is a 147-sample compensated Q6 IMU window (approximately 49 Hz).
`geometryFeatures.py` reconstructs each trajectory and selects 37 fixed
time indices including endpoints. Resample those positions to 16 equally
spaced arc-length points. The CNN channels are squared forward chord
distances at lags 1, 2, 4 and 8, absolute path length in metres and
squared closure distance. Squared distances are divided by
max(path_length, 0.015 m)^2; endpoint indices clamp. No Gaussian smoothing,
centering, logarithms, covariance or angle normalization are required.

Standardize each channel using checkpoint mean/std and clip to ±10.
Conv1d 6→8 and 8→8 both use kernel 3, stride 1, zero padding 1 and ReLU.
Average pooling (kernel/stride 4) and global maximum pooling concatenate
to 40 values, followed by dense 40→16 (ReLU) and 16→5 (logits).
Weights follow PyTorch Conv1d (output, input, kernel) and Linear
(output, input) conventions. Use argmax; a PC/static-region decision FSM
can confirm a new class after 20 consecutive identical predictions.

Default training uses 3,200 updates and source quotas 6 O / 96 A / 26 S
per batch. After source sampling, half of examples are independently
shifted by one of −16, −8, +8 or +16 Q6 samples, using zero-motion
padding; reconstruct geometry after shifting. This is explicit training
augmentation, not new independent S data. Validation windows remain
unchanged. Seed 6 retrained to identical weights and scaler on the
tested GPU/software environment.

A 257-entry mantissa LUT for square root and reciprocal and a 257-entry
quarter-wave sine/cosine LUT, with 24 fractional table bits and 16-bit
interpolation fraction, preserved all selected validation classifications
and confirmed outputs in the numerical replay (60,006 windows).
Remaining arithmetic was floating point: this is not bit-accurate
fixed-point verification. Full metrics are in
`models/geometry_classifier_metrics.json`. FPGA synthesis and resource
measurements are still required.

For SNN work, install `SNN/requirements.txt` as well:

```bash
python SNN/search.py --config SNN/configs/mixture_search.yaml --device cuda
```

The other SNN configurations remain available. See [SNN README](../SNN/README.md).

For the staged joint search, use the same source-aware sampler explicitly:

```bash
python SNN/joint_search.py --dataset .build/trainingData_OAS/dataset.npz --results SNN/results/joint-oas --device cuda
```


## Direct CNN

The direct IMU CNN and its architecture/feature sweeps default to the same
source-tagged O/A/S training view and source quotas as the geometry model:

```bash
python CNN_direct/cnn_mlp.py
python CNN_direct/cnn_architecture_experiments.py
python CNN_direct/cnn_feature_experiments.py
```

All three use the 9,475 selected training recordings (475 O, 2,000 A,
7,000 S; all three preprocessing modes), 48 batches per epoch and O/A/S
quotas of 6/96/26 at batch size 128. The previous extra normalized-domain
gain/noise augmentation is disabled: A is already sensor-conditioned,
and O and S should not be silently transformed. The fixed original-only
holdout is split deterministically into 150 validation and 149 test
recordings in FIR mode, preserving recording IDs and never moving an
original generator-fit recording into evaluation. Both parts have been
used in previous validation experiments; this is not a blind test.
Each script supports `--dataset` for explicitly selecting an archive and
`--results` to choose an output directory. Training prints actual source
draw counts; the direct CNN also writes source_sampling.json.

The whole-session holdout script intentionally uses the original archive:
pretrained synthetic models and augmented parents may include the held-out
session. Including generated data in that experiment requires regenerating
A and refitting S independently for every fold.
