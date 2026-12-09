# Gesture training

Use Python 3.11+ from the repository root. Install a PyTorch build suitable
for your GPU, then the remaining requirements.

```bash
python -m pip install -r CNN_geo/training-requirements.txt
python PCFiles/dataset/prepareTrainingMixture.py
python CNN_geo/trainGeometryClassifier.py --device auto
```

Preparation downloads the exact tested processed A and S pools from the
versioned GitHub release `gesture-training-data-v1`, checks SHA-256,
and builds the source-tagged mixture under `.build/`. Large data archives
are not committed to Git. Existing directories are retained; use a new
output directory to rebuild the mixture. The release includes processed
Q6/Q12 windows and provenance, not the generated raw archives. To rebuild
raw archives and rerun the novelty audit from original data on Linux:

```bash
python PCFiles/dataset/prepareTrainingMixture.py --regenerate --jobs 8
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

## Geometric CNN

`CNN_geo/models/geometry_classifier.npz` contains the 1,733-parameter
CNN (11,408 MACs/inference), feature scaler, class order and confirmation
thresholds. Six training seeds achieved 5,373/5,382 correct original
validation predictions (99.83%). All 648 expected continuous detections
were confirmed exactly once, with no incorrect geometric class entries
and all 324 inter-gesture stroke–idle–stroke sequences preserved.
Across all six seeds, the shortest correct run is 31 and the longest
incorrect geometric run is 22 predictions. These are repeatedly used
validation/calibration recordings, not an independent test.

For each compensated Q6 window of 147 samples, reconstruct the 3D path,
select 37 fixed time indices and resample to 16 equally spaced arc-length
points. Six channels: squared forward chords at lags 1, 2, 4 and 8,
path length in metres, squared closure. Divide squared distances by
max(path_length, 0.015 m)^2; clamp endpoint indices. No Gaussian smoothing
or coordinate centering. Standardize with checkpoint mean/std and clip ±10.

Conv1d 6→12→12 (kernel 3, stride 1, zero padding 1, ReLU).
Concatenate average pooling (kernel/stride 4) and global maximum pooling
to 60 values; dense 60→16 (ReLU)→5 logits. PyTorch weight layout:
Conv1d (output, input, kernel), Linear (output, input).
Argmax, then confirm a candidate class after 27 consecutive predictions
for square/triangle/circle or 10 for idle/stroke.

Training: 4,000 updates; batch quotas 6 O / 96 A / 26 S. Keep 30% of
windows unchanged, shift 45% by ±8 or ±16 samples, and truncate 25%
by ±32, ±48, ±64 or ±80 samples with compensated-zero padding. Assign
truncated geometric examples to stroke if the retained original path
fraction is below 60%; otherwise retain their original label. These
are training augmentations, not new independent S data. Validation
windows are unchanged. The exported default seed retrained to identical
weights and scaler on the tested GPU/software environment.

A 257-entry mantissa square-root/reciprocal LUT and quarter-wave sine LUT
(24 fractional table bits, 16 interpolation fraction bits) changed one
of 360,036 raw predictions across all six models and 60,006 windows.
No continuous predictions or confirmed transitions changed. Remaining
arithmetic was floating point: full fixed-point verification and
FPGA synthesis are still required. See
`CNN_geo/models/geometry_classifier_metrics.json` for aggregate metrics.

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
python CNN_direct/direct_cnn_hls_export.py
```

All three use the 9,475 selected training recordings (475 O, 2,000 A,
7,000 S; all three preprocessing modes), 48 batches per epoch and O/A/S
quotas of 6/96/26 at batch size 128. The previous extra normalized-domain
gain/noise augmentation is disabled: A is already sensor-conditioned,
and O and S should not be silently transformed. The fixed original-only
holdout is used entirely for validation: 299 original recordings in FIR
mode, preserving recording IDs and never moving an original generator-fit
recording into evaluation. This is about 38.6% of the 774 original
recordings. No test subset is created; a separate test set will be added
when new test recordings are available.
Each script supports `--dataset` for explicitly selecting an archive and
`--results` to choose an output directory. Training prints actual source
draw counts; the direct CNN also writes source_sampling.json.
The main direct CNN appends squared acceleration and gyroscope magnitudes to
the six per-axis inputs. For each sensor group it computes `x*x + y*y + z*z`
after applying the saved per-axis mean/std normalization; no square root is
used. FPGA inference must use the same normalization order and sum-of-squares
scaling, with enough accumulator width to avoid overflow. The checkpoint and
`preprocessing.npz` identify this input transform.
The exporter folds BatchNorm, verifies its floating-point reference against
PyTorch, compares candidate fixed-point formats on FIR validation recordings,
and writes `direct_cnn_constants.h`, numeric-check results, and validation
vectors under `.build/direct_cnn_hls/`. Its activation sweep includes wider
integer ranges for the squared-magnitude inputs; a format is exported only
when validation predictions match PyTorch and no saturation or accumulator
overflow occurs. The selected model uses 24:9 activations and 12:3 weights.
The exporter also derives per-layer HLS MAC accumulator widths from a
worst-case bound over the full signed activation range and quantized weights.
The current HLS constants and FIR C-simulation vectors are bundled in
`VitisFiles/hls/CNN_direct/model/`; regenerating them requires the checkpoint,
preprocessing parameters and validation dataset.
The checked-in vector bundle currently has 150 windows from the previous
split. Retrain and re-export to create vectors for the full 299-recording
validation set before refreshing `direct_cnn_constants.h`,
`validation_input_q12.txt`, and `validation_expected_fixed.txt` in the
bundled model directory.

The separate HLS core and testbench are in `VitisFiles/hls/CNN_direct/`.
Run the repository's Vitis HLS Tcl flow from the root. It uses a complete
`.build/direct_cnn_hls/` export when available and otherwise uses the bundled
model package:

```bash
IMU_BUILD_DIR="$PWD/.build" IMU_HLS_CORE=direct_cnn \
    vitis-run --mode hls --tcl scripts/setup_hls.tcl
```

This C-simulates the core against the fixed-point reference, synthesizes it for
the PYNQ-Z2, and exports an IP package. It does not yet connect the core to a
Vivado block design; validate that the live hardware supplies the same Q12
preprocessed windows before integration.

The whole-session holdout script intentionally uses the original archive:
pretrained synthetic models and augmented parents may include the held-out
session. Including generated data in that experiment requires regenerating
A and refitting S independently for every fold.
