# Train the v3-0002 SNN

From the repository root, using the existing GPU environment:

```bash
.build/snn-gpu-venv/bin/python SNN/train_snn.py --device cuda
```

The trainer reads the shared `.build/trainingData_OAS_v2/dataset.npz` and its export metadata. It downloads the pinned dataset automatically if missing; to prepare it manually, run `python PCFiles/dataset/prepareTrainingMixture.py`. To use
another compatible export, pass `--dataset PATH`. It uses the recording splits
in the export and samples training windows across the three preprocessing modes
with shared O/A/S quotas and class-balanced weights (48 batches per epoch). It holds out validation recordings and evaluates FIR, IIR,
and compensated unfiltered inputs separately. The network receives the same
six Q12 IMU channels in every mode.

Training starts from scratch and defaults to 25 epochs. The trainer prints loss,
accuracy, and macro F1 for each mode and exports the epoch with the highest mean
validation macro F1, using worst-mode macro F1 to break ties. Use `--device cpu`
for a CPU run or `--epochs` to override the training duration. Install the two
packages in `requirements.txt` if using a new environment.

The output is `.build/snn-training/snn_weights.h` by default, or the path passed
with `--output`. It contains the signed Q12 weights and biases, Q15 leak, and Q12
thresholds consumed directly by [Vitis HLS](../VitisFiles/hls/SNN/SNN.cpp). To deploy
new weights, use the generated header as `VitisFiles/hls/SNN/snn_weights.h` and
rebuild the SNN IP. The existing golden score vectors belong to the original
checkpoint and need to be regenerated for score comparisons after switching
weights.

## Evaluate the independent test recordings

From the repository root, run `python3 SNN/evaluate_test.py`. The script reads
`TestData/raw`, runs the training export's preprocessing, and scores the
compensated unfiltered, FIR and IIR windows with the HLS C++ source and its
current weight header. It needs NumPy, SciPy, g++ and the Vitis HLS headers.
Use `--vitis-include` if Vitis is installed outside the detected locations.

The evaluator prefers recorded cue metadata. For CSV-only captures it checks
the sample grid and reconstructs the cues using the recorder's four-second
lead-in, three-second gesture and four-second follow-through. It retains
recordings with near-rail ADC samples and reports them. This is software replay
of cue-aligned windows using the causal filter reference.

By default, `.build/snn-test-results/` contains `summary.json` with accuracy,
macro F1 and confusion matrices, and `predictions.csv` with the raw Q12 scores
and class predicted for each recording and mode.
