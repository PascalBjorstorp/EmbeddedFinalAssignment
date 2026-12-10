# Direct-input SNN

The deployed SNN is `direct_mix_late_pointwise` (14,208 parameters, seed 44,
epoch 59). Frozen fixed-point weights, provenance and 1,500 independent
integer-reference regression vectors are tracked under
`VitisFiles/hls/SNN/`. It returns zero-based classes.

Install the training requirements and reproduce the selected recipe on Linux:

```bash
python -m pip install -r CNN_geo/training-requirements.txt
python SNN/sweep_snn_gyro_synthetic.py --noise .2 --synthetic 0.3333333333333333 --workers 1 --threads 2 --seed 44
```

This starts from scratch and uses 60 epochs, 48 steps/epoch, batch 32,
20% gyro augmentation and source fractions 2/15 O, 8/15 A, 1/3 S.
The frozen checkpoint was selected using validation; exact training weights
may depend on numerical libraries and CPU scheduling. Export a newly
trained checkpoint into a separate directory:

```bash
python SNN/export_hls.py --checkpoint .build/snn-gyro-synthetic-sweep/synthetic33_noise20/best.pt
```

Check the export and C-simulation vectors before replacing tracked weights.
The exact float training checkpoint and history for the selected export
were not available in the audited checkout; the integer export is complete.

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
