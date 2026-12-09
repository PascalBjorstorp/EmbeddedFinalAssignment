# Gesture training

Use Python 3.11+ from the repository root. Install a PyTorch build suitable
for your GPU, then the remaining requirements.

```bash
python -m pip install -r CNN_geo/training-requirements.txt
python PCFiles/dataset/prepareTrainingMixture.py
python CNN_geo/trainGeometryClassifier.py --device auto
```

Preparation downloads the exact processed training archive from the
versioned GitHub release `gesture-training-data-v2`, verifies SHA-256, and
installs it at `.build/trainingData_OAS_v2/`. The trainers also install it
automatically on first use. All three network trainers use
this dataset by default. Previous caches are not silently reused.

| Source | Training recordings |
|---|---:|
| Original (O) | 475 |
| Augmented (A), temporal augmentation v2 | 4,000 |
| Independent synthetic (S), original physics | 900 |
| Independent synthetic (S), regular boundary v2 | 600 |
| Independent synthetic (S), difficult boundary v2 | 600 |
| Total | 6,575 |

There are also 299 unchanged original validation recordings. Each recording
contains 147 samples × 6 axes in Raw/FIR/IIR, with Q6 and Q12 representations.
All generated data are training-only; lineage identifies each augmentation's
original parent and the synthetic generator. No test recordings are included.

The source fractions are 1/6 O, 2/3 A, 1/6 S (16/64/16 at batch size 96).
Within each source, per-batch class quotas are balanced across available classes; fractional source quotas carry across batches.
For synthetic squares and triangles, the pool proportions are 70% original
physics, 20% regular and 10% difficult. Synthetic circles use original physics
only. Idle and stroke use measured and augmented data. Sampling weights
are stored per recording in the manifest and honored by the shared sampler.

Selection is based on the **temporal CNN**, not GeoCNN. The eight-way source-ratio sweep (six seeds each) found 98.51% on 500 real
recordings × 3 filters at 16/64/16, versus 98.43% at 32/48/16 and 97.32%
without synthetic data. This is not a blind test or evidence
that every network will attain this accuracy. The released archive freezes
the tested windows; different trainers retain their own models and recipes.
Use `--archive path/to/gesture-training-data-v2.tar` for offline installation.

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

Historical exported model: 4,000 updates; historical batch quotas 6 O / 96 A / 26 S. New training uses the shared v2 source fractions. Keep 30% of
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

## Spiking neural network

Train the fixed v3-0002 architecture on the three preprocessing modes in the
shared v2 export:

```bash
.build/snn-gpu-venv/bin/python SNN/train_snn.py --device cuda
```

See the [SNN README](../SNN/README.md) for the HLS header output and options.

## Direct CNN

The direct IMU CNN and its architecture/feature sweeps default to the same
source-tagged O/A/S training view and source quotas as the geometry model:

```bash
python CNN_direct/cnn_mlp.py
python CNN_direct/cnn_architecture_experiments.py
python CNN_direct/cnn_feature_experiments.py
python CNN_direct/direct_cnn_hls_export.py
```

The direct trainers use the 6,575 shared training recordings (475 O, 4,000 A,
2,100 S; all three preprocessing modes), 48 batches per epoch and the
shared source fractions and recording weights. The previous extra normalized-domain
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
