# Paired v3-0002 fine-tuning on gesture-training-data-v2

Both arms **start from the same existing 96.32% fixed-point checkpoint**, included as
`v3_0002_baseline.pt`. This is a fine-tuning comparison, not a from-scratch rerun
or a reproduction of the temporal CNN training mix. The deployed architecture,
weights at epoch 0, encoder, decay constants, Q12/Q8 arithmetic, validation
recordings, learning rate, and update count are the same in both arms. No existing
checkpoint, Vivado project, or Git branch is modified. No checkpoint is selected
automatically.

## Run locally

Unzip this package, then get the exact **gesture-training-data-v2.tar** from
[GitHub Releases](https://github.com/PascalBjorstorp/EmbeddedFinalAssignment/releases/tag/gesture-training-data-v2).
Its SHA-256 is `6057008cad53e4b0e51be47037708e7394aa0e1b5b848a2b4084525eb50d8ab5`.
Open a terminal in the folder containing `train_v2_pair.py`. Use Python 3.11+
with PyTorch installed for your device, then:

```bash
python -m pip install -r requirements.txt
tar -xf /path/to/gesture-training-data-v2.tar
python train_v2_pair.py --out results train --dataset trainingData_OAS_v2/dataset.npz --arm both --device cpu
```

If you already installed the GitHub dataset, give its existing
`.build/trainingData_OAS_v2/dataset.npz` path instead. Change `--device cpu` to
`--device cuda` if you have a compatible PyTorch/CUDA install. You can run
`--arm oa` or `--arm oas` separately with the same `--out`; use the exact same
training settings for both. Rerunning the same command resumes at the last
complete epoch. Use a fresh output directory to change training settings.

The default is 30 QAT epochs at 1e-5, 48 batches/epoch, batch size 32. In OA,
half the draws are clean originals and half are v2 augmentations. In OAS, 1/6
of all draws are replaced by independent v2 synthetic examples using the
release weights within each class. Each replacement has the same label and
preprocessing view as the removed augmentation. Original examples, batch
positions, label sequence, and filter sequence are exactly matched. The OAS
mix is therefore 1/2 original, 1/3 augmented, 1/6 synthetic on average.
All models use the same fixed validation consisting of 299 real recordings,
each viewed with FIR, IIR, and compensated unfiltered preprocessing.
Validation accuracy/F1 are computed by separate integer replay; validation
cross-entropy is from the quantization-aware model. The curves are for
checkpoint selection, not an independent test or proof of generalization.

## Plot and choose the epoch

```bash
python train_v2_pair.py --out results plot
python train_v2_pair.py --out results select --arm oa --epoch 12
```

Replace `oa` and `12` with your choice, or choose `--epoch 0` to retain the
existing model. Plot produces `validation_curves.png`, its editable SVG,
`comparison.csv`, and `summary.json` (candidate epochs only, no selection).
It runs automatically after a successful `--arm both` run. The select command
creates a separate inference checkpoint in `results/selected/`; it does not
replace the shipped weights. Epoch files contain optimizer state for resume.
Training metrics in the two runs are not directly comparable because they see
different examples. Prefer the earliest stable FIR/IIR plateau if later gains
are small and validation loss is rising. Use unseen captures to confirm the
pick if available.
