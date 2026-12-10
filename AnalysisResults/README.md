# Reproducible report measurements

The final system has three classifiers: GeoCNN, Direct CNN V3 and SNN.

From the repository root:

```sh
python3 -m pip install -r CNN_geo/training-requirements.txt
python3 AnalysisResults/generate_figures.py
python3 AnalysisResults/evaluate_networks.py --vitis-include /path/to/Vitis/include
python3 AnalysisResults/collect_hardware.py
```

The first command after installation generates seven figures in SVG and PNG
under `.build/report_figures`, without training or FPGA tools. Evaluation
compiles the tracked HLS tops with g++ and compares all three networks on
the same 500 cue-aligned test recordings in all three modes. GeoCNN uses
Q6 inputs; the other two use normalized Q12 inputs. This is fixed-point
software inference, not a continuous gesture event or on-board test.
The evaluation preserves per-recording predictions, confusion matrices,
macro F1 and model/source hashes. The test recordings have been used
during development and are not an untouched final generalization study.

- `classification/`: common fixed-point test results and GeoCNN continuous
  validation (threshold 27; original validation recordings).
- `hardware/`: final HLS latency, estimated resources and timing;
  whole-design placed utilization and post-route timing for the three DFX
  configurations; PR Verify evidence; historical optimization sweeps.
  HLS BRAM18K estimates and Vivado BRAM36-equivalent tile counts are distinct.
- `dataset/`: exact released sample selection and sampling weights,
  normalization, generator quality reports and 234 historical dataset
  selection runs. The selection studies used an experimental compact CNN
  that is not part of the final system. They are development evidence,
  not accuracy measurements of the three deployed models.

Existing calibration results and MATLAB filter/sampling analyses remain in
their original tracked locations. Generate new plots from the tracked data
rather than committing duplicate images.

## Dataset and model provenance

Install the frozen dataset with
`python3 PCFiles/dataset/prepareTrainingMixture.py`. The release archive is
checksum-pinned. The selected generation code is in
`PCFiles/dataset/release/`; `python3 PCFiles/dataset/regenerateRelease.py`
reconstructs the mixture in an ignored directory. On Linux the assembly
was verified against the already generated components: every array matched
the release. A new complete generator run has not been verified.

The final GeoCNN model, all three sets of HLS constants and regression vectors
are tracked. The exact Direct CNN V3 and SNN floating-point training
checkpoints and their training histories were unavailable in this checkout.
Do not use the older Direct CNN checkpoint in place of V3. The deployed
integer inference can be reproduced without either missing checkpoint.
The SNN recipe and exporter are documented in SNN/README.md.

## Hardware verification

The updated Tcl successfully reconstructed a fresh block design using the
current exported HLS IP. The existing final implementation passed setup
and hold timing and PR Verify. A complete new synthesis/place/route from
a clean checkout has not been run as part of this audit. An intermittent
runtime DFX bitstream error was previously observed; its cause has not
been established. The live FPGA was not changed during this audit.
