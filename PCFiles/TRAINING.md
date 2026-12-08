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

## Selected geometry classifier

`models/geometry_classifier.npz` contains the selected floating-point
25 → 64 → 32 → 5 ReLU MLP (3,909 trainable parameters), scaler and class
ordering. Seed 123, selected from six tested seeds, reproduced 897/897
original validation predictions. Mean across all six seeds was 99.93%
(4/5,382 errors), with 648/648 continuous detection tests passed on 36
calibration gestures, across seeds and modes. The full metrics are in
`models/geometry_classifier_metrics.json`. These are repeated same-session
validation results, not independent testing or a guarantee of generalization.

Use `geometryFeatures.py` for reference trajectory reconstruction, sliding
window integration and 25 features; `compactGeometryFeatures.cpp` is the
equivalent native feature kernel (double precision input, float output).
The model consumes 147-sample windows of compensated Q6 values (six
channels, approximately 49 Hz); extract geometry, standardize by saved
mean/std, clip to ±10, then apply the MLP. Weights follow PyTorch Linear
convention (output × input); use ReLU after the first two layers, argmax on
the five logits. This is a conventional MLP, not an SNN. No FPGA resource,
fixed-point or synthesis claim is made.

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
