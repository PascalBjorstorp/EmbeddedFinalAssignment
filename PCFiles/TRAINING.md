# Gesture training

Use Python 3.11+ from the repository root. Install a PyTorch build suitable
for your GPU, then the remaining requirements.

```bash
python -m pip install -r CNN_geo/training-requirements.txt
python PCFiles/dataset/prepareTrainingMixture.py
python CNN_geo/trainGeometryClassifier.py
```

Preparation downloads the exact processed training archive from the
versioned GitHub release `gesture-training-data-v2`, verifies SHA-256, and
installs it at `.build/trainingData_OAS_v2/`. The trainers also install it
automatically on first use. All three final network trainers use
this dataset by default, with their own sampling recipes. Previous caches are not silently reused.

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

The dataset mixture was selected using a historical compact-CNN experiment, not the deployed GeoCNN. That experimental network is no longer a supported component. The eight-way source-ratio sweep (six seeds each) found 98.51% on 500 real
recordings × 3 filters at 16/64/16, versus 98.43% at 32/48/16 and 97.32%
without synthetic data. This is not a blind test or evidence
that every network will attain this accuracy. The released archive freezes
the tested windows; different trainers retain their own models and recipes.
Use `--archive path/to/gesture-training-data-v2.tar` for offline installation.

## Geometric CNN

`CNN_geo/models/geometry_classifier.npz` contains the 1,733-parameter
CNN (11,408 MACs/inference), feature scaler, class order, confirmation
thresholds and the training seed (8128). The HLS constants are exported from
this checkpoint. Its training curve (loss and learning rate of every update,
validation accuracy every 100 updates) is stored next to it in
`geometry_classifier_training.json` and plotted in
`geometry_classifier_training.png`; the training script writes both for every
run. The checkpoint gets 897/897 correct validation windows. The sliding
window replay over the 299 validation recordings (88,032 windows, 540
geometric runs) has a shortest correct run of 32 and a longest wrong
geometric run of 14 predictions, with no missed and no false shapes
(`AnalysisResults/classification/geo_continuous_validation.json`). The six
seeds of this recipe (42, 123, 2026, 7, 314 and 8128) made 3, 3, 4, 3, 3 and 0
errors on the 897 validation windows. Seed 8128 has the fewest errors and is
the exported one, so these numbers are not an independent test.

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

Exported model: seed 8128, 4,000 updates of 128 windows, AdamW (learning rate
0.003, weight decay 0.001, cosine schedule to 0.0002) and the shared v2 source
fractions (1/6 O, 2/3 A, 1/6 S). Keep 30% of windows unchanged, move 45% by
±4, ±8, ±12 or ±16 samples, and truncate 25% by one of 13 offsets between
±24 and ±80 samples (`PARTIAL_SHIFTS` in the script). Original recordings fill
a moved window with the samples of their recorded stream around the window,
so it holds real motion;
samples beyond the recording, augmented recordings and synthetic recordings
get zero-motion padding. Assign truncated geometric examples to stroke if the
retained original path fraction is below 60%; otherwise retain their original
label. These are training augmentations, not new independent S data.
Validation windows are unchanged.

A 257-entry mantissa square-root/reciprocal LUT and quarter-wave sine LUT
(24 fractional table bits, 16 interpolation fraction bits) changed one
of 360,036 raw predictions across all six models and 60,006 windows.
No continuous predictions or confirmed transitions changed. Remaining
arithmetic was floating point: full fixed-point verification and
FPGA synthesis are still required. See
`CNN_geo/models/geometry_classifier_metrics.json` for aggregate metrics.

`trainGeometryClassifier.py` also reports, for the 299 validation recordings, the longest run of the true shape and of
a wrong shape when the window slides over each whole recording (a shape is confirmed after 27 equal predictions).

### Reproduce the checkpoint and its curve

```sh
python3 PCFiles/dataset/prepareTrainingMixture.py      # installs the pinned v2 archive in .build/
python3 CNN_geo/trainGeometryClassifier.py --seed 8128 --output .build/geometry_classifier.npz
python3 CNN_geo/plotTrainingCurve.py .build/geometry_classifier_training.json
```

On an NVIDIA GeForce GTX 1080 (CUDA) with PyTorch 2.7.1+cu118 and NumPy 1.26.4
this run gives weights, scaler and metrics identical to the committed
checkpoint, and `geometry_classifier_training.json` is the curve of that run.
The other five seeds of the recipe also give identical weights on this setup.
The same seed does not give the same weights on other hardware or software:
a CPU run of seed 8128 ends at different weights (6 validation errors instead
of 0). The training file therefore records the device, the PyTorch version and
the SHA-256 of the dataset file next to the curve. The committed
checkpoint and curve are the reference.

## Spiking neural network

The deployed SNN is direct_mix_late_pointwise, seed 44, epoch 59. Its quantized export and golden scores are tracked; the following training entry point is a starting point for retraining, not a guarantee of reproducing the frozen checkpoint:

```bash
python SNN/sweep_snn_gyro_synthetic.py --noise .2 --synthetic 0.3333333333333333 --workers 1 --threads 2 --seed 44
```

See the [SNN README](../SNN/README.md) for the HLS header output and options.

## Direct CNN

The Direct CNN trains on the same O/A/S mixture as GeoCNN.

```bash
python CNN_direct/cnn_mlp.py
python CNN_direct/direct_cnn_hls_export.py
```

The default Direct CNN is the 12-channel strided model (2,525 trainable
parameters), retaining the six normalized axes and the two squared-magnitude
features. Its checkpoint and scaler are saved under
`CNN_direct/results/strided_12_experiment/`.
Training uses all three filters for 6,575 training recordings and draws
48 weighted batches per epoch. Each batch uses the shared source fractions.
Training applies time warping and gain changes in sensor units. FIR validation
uses the fixed holdout of 299 original recordings. The training script writes
its checkpoint, scaler and draw counts to the architecture-specific results
folder.

The main direct CNN appends squared acceleration and gyroscope magnitudes to
the six per-axis inputs. For each sensor group it computes `x*x + y*y + z*z`
after applying the saved per-axis mean/std normalization; no square root is
used. FPGA inference must use the same normalization order and sum-of-squares
scaling, with enough accumulator width to avoid overflow. The checkpoint and
`preprocessing.npz` identify this input transform.
The exporter folds all three BatchNorm layers, checks its floating-point
reference against PyTorch, then validates 24:9 activations and starts with
12:3 weights. If weight quantization changes a validation prediction, it tries
14:3, 16:3 and 18:3 weights in order, selecting the narrowest format that
matches every PyTorch prediction without saturation or accumulator overflow.
The generated constants and C-simulation vectors are written directly to the
tracked `VitisFiles/hls/CNN_direct/model/` folder, so `git status` will show
them for review and commit. Export metadata remains under
`.build/direct_cnn_hls/`.
The exporter also derives per-layer HLS MAC accumulator widths from a
worst-case bound over the full signed activation range and quantized weights.
The strided HLS core uses three convolutions (8→12, 12→12, 12→12; kernel/stride
7/4, 5/2, 5/2), four rounded average bins plus a global maximum, and a
60→5 classifier. The top-level streaming interface is unchanged.

The checked-in model package is the selected V3 export. Retraining and exporting replaces the tracked constants and vectors; inspect the resulting diff before committing.

The core lives in `VitisFiles/hls/CNN_direct/` and uses `VitisFiles/hls/tb_window_cnn.cpp`.
Run the repository's Vitis HLS Tcl flow from the root; it builds the bundled model package:

```bash
IMU_BUILD_DIR="$PWD/.build" IMU_HLS_CORE=direct_cnn \
    vitis-run --mode hls --tcl scripts/setup_hls.tcl
```

This C-simulates the core against the fixed-point reference, synthesizes it for
the PYNQ-Z2, and exports its IP for the gesture project.
