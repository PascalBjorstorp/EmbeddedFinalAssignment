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

## Selected geometric CNN

`models/geometry_classifier.npz` contains the selected floating-point
spatial CNN (9,781 parameters), channel scaler and class ordering.
Seed 123 achieved 897/897 original validation predictions, and the six-seed
mean was 99.89% (6/5,382 errors). All 648 continuous detection tests passed
on 36 calibration gestures across seeds and modes, with stride one and at
least five consecutive correct predictions per event. The shortest correct
run was 25 windows. The full metrics are in
`models/geometry_classifier_metrics.json`. These are repeatedly used
same-session validation recordings, not independent testing.

The model consumes 147-sample compensated Q6 windows (approximately 49 Hz).
`geometryFeatures.py` reconstructs, smooths and resamples each trajectory
at 16 equally spaced arc-length positions. Its `cnn_features` function
returns 16 channels at each point: squared forward/backward chord distances
for lags 1, 2, 3, 4, 6, 8; adjacent chord dot products at lags 1 and 2;
absolute path length and squared closure distance. Endpoint indices are
clamped. All input channels pass through three 1D convolutions (16 to 16,
kernel 3, stride 1, padding 1) with ReLU. Average pooling (kernel and stride
4) and global maximum pooling produce 80 values for a dense 80/64/32/5 head.
The two hidden dense layers use ReLU; classify by argmax of the five logits.

Standardize each channel using the checkpoint mean/std and clip to ±10.
Weights follow PyTorch Conv1d (output, input, kernel) and Linear
(output, input) conventions. Default training uses 2,400 optimizer updates
and the O/A/S quotas above. The previous 25-feature MLP is a baseline,
not the deployed CNN. `compactGeometryFeatures.cpp` describes that older
baseline only; it is not the CNN feature kernel. Fixed-point validation
and synthesis of the new CNN are still required.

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
