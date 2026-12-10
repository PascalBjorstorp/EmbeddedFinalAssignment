# Direct-input SNN for PYNQ-Z2

The `SNN` Vitis HLS component builds `SNNClassify` for `xc7z020clg400-1` with an 8 ns clock. It uses the weights in `direct_weights.h`.

## Frozen checkpoint and verified behavior

- `direct_mix_late_pointwise`, seed 44, epoch 53. This checkpoint was chosen by validation (tied strongest late validation floor on square/triangle, with higher late validation accuracy), not for the highest test score. Its validation accuracy was 99.16%; the reused real benchmark was 91.8% FIR, 92.6% IIR and 91.8% unfiltered. FIR/IIR mean: 92.2%. The model family's three-seed median was 92.8%, not the score of this checkpoint.
- Signed Q12 samples are repeated twice and routed through grouped 9-tap Conv–LIF, dense pointwise Conv–LIF, 7-tap dilation-3 Conv–LIF and an integrated weighted spike readout. All history, membranes and sums start at zero each 147-sample window. FIR/IIR, calibration and normalization stay upstream.
- `SNNClassify` accepts 147 transferred 96-bit words (GX, GY, GZ, AX, AY, AZ from low to high) and outputs a one-based class and valid pulse. `SNN` is the diagnostic top and returns five signed 32-bit integer scores and a zero-based class. Class order is idle, square, triangle, circle, stroke. Ties take the first index. Both tops keep the previous stream and reset configuration.
- Verified on the host using the repo's real `snn.h`, an arbitrary-precision integer library and a stream simulation shim. Two test executables matched 7,500 raw scores and 1,500 class outputs for the `SNN` top and 1,500 class outputs for `SNNClassify`. Golden scores come from the independent Python integer replay, not from either C++ top. The packed vectors are from the normalized Q12 boundary. The shim does not model RTL backpressure or timing.

## Build and verify

Open the existing `SNN` component in Vitis and use `hls_config.cfg` for C simulation, synthesis and IP packaging. To run the class and score regressions from the terminal, configure the Vitis environment first, then run these commands from the repository root.

```bash
cd VitisFiles/hls/SNN
vitis-run --mode hls --csim --config hls_scores.cfg --work_dir ../../../.build/snn-direct-scores
vitis-run --mode hls --csim --config hls_config.cfg --work_dir ../../../.build/snn-direct-classify
v++ --compile --mode hls --config hls_config.cfg --work_dir ../../../.build/snn-direct-classify
vitis-run --mode hls --package --config hls_config.cfg --work_dir ../../../.build/snn-direct-classify
```

`hls_config.cfg` selects `tb_classify.cpp`. `hls_scores.cfg` selects `tb_direct.cpp`. Both use `golden_vectors.bin`, with 500 windows each for unfiltered, FIR and IIR inputs in that order. Each window contains 147×6 little-endian int16 values in model order, followed by five little-endian int32 scores. The original v3-0002 testbench and weight importer are retained for the original checkpoint.

## Import into Vivado

Add the packaged `SNNClassify` directory containing `component.xml` to the Vivado IP repository. Source `VivadoFiles/NeuralNetwork/SNN.tcl` to create the `SNN` block design. The Tcl loads the adjacent `snn_class_index.vhd` if needed. If the project already contains the SNN partition, use **Report IP Status → Upgrade Selected** on its `SNNClassify` instance and update the DFX block design container.

Check the DFX partition fit, routed setup and hold slack at 8 ns, and the inference window deadline after replacing the packaged IP. The supplied host tests cover model arithmetic and packed lane order. RTL backpressure and board operation require a hardware build.

`checkpoint.json` records provenance and fixed-point constants. `host_scores.log` and `host_classes.log` contain the supplied portable host verification results. The HLS configurations use the Vitis stream headers. The `host/` shim supports standalone compilation.
