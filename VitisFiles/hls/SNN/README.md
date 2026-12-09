# Validated v3-0002 SNN

This Vitis HLS component targets the PYNQ-Z2 (`xc7z020clg400-1`) with an 8 ns clock constraint. `snn_weights.h` contains the exact signed Q12 weights and biases from `SNN_v3_0002_Validated_HLS_Golden.zip`. The build has no dependency on the floating-point checkpoint or the FIR/IIR HLS components.

## Class output in GestureIntegration

The free-running `SNNClassify` HLS IP in `SNN_NN` exposes a 3-bit `prediction` and a one-clock `prediction_ap_vld` pulse. It accepts a window whenever 147 samples are transferred on its ready/valid input stream. The class codes are 1 for idle, 2 for square, 3 for triangle, 4 for circle and 5 for stroke. The runner expects 0–4 on the RM's `nn_class` port, so the SNN RM has to subtract 1 from the prediction (invalid codes map to 7). GeoCNN and DirectCNN already emit zero-based classes and connect straight through.

To synthesize and package this interface, use the same component configuration with the HLS top overridden. Add the exported IP directory to the Vivado IP repository.

```bash
cd VitisFiles/hls/SNN
source /tools/2026.1/Vitis/settings64.sh
work=../../../.build/snn-free-running
v++ --compile --mode hls --config hls_config.cfg --hls.syn.top=SNNClassify --hls.package.ip.version=1.1 --work_dir "$work"
vitis-run --mode hls --package --config hls_config.cfg --hls.syn.top=SNNClassify --hls.package.ip.version=1.1 --work_dir "$work"
```

Run the C-sim testbench with `--hls.csim.argv=--class-only` and pass the same top override to verify the one-based predictions. Both HLS tops share the exact integer inference function.

## Golden verification stream

The top function is `SNN`. Each `ap_ctrl_hs` transaction accepts 147 transfers on `samples` and returns one transfer on `results`. Both are AXI4-Stream data streams. The fixed transaction length defines window boundaries. For continuous inference, hold `ap_start` high and drive both stream handshakes. The core clears its encoder accumulators, histories, membranes and readout sums at the beginning of each transaction. The upstream IMU preprocessing runs continuously.

| Port | Width | Data layout |
|---|---:|---|
| `samples` | 96 | Signed Q12 lanes from low to high are GX, GY, GZ, AX, AY, AZ. Wire the `imu_window` data, valid and ready signals directly to the corresponding stream signals. |
| `results` | 168 | Bits 159:0 contain five signed 32-bit integrated Q12 scores, lowest word first. Bits 167:160 contain the winning index. |

Score order is idle, square, triangle, circle, stroke. Ties choose the first class. At the input boundary the encoder reads axes in AX, AY, AZ, GX, GY, GZ order and emits interleaved positive and negative spikes for two ticks per sample. Both causal convolutions place the current tick at tap 6. The LIF update rounds leakage to Q12, then rounds the sum of leakage and drive to Q8 before saturating the membrane and comparing against the signed Q12 threshold.

## Six-port Vivado block

`SNN Classifier` exposes `rst` (synchronous active high), `clk`, `nn_start`, `nn_data[95:0]`, `predict_Ready` and `predictions[2:0]`. Assert `nn_start` on each rising edge that supplies a sample. After 147 accepted samples, wait for the one-clock `predict_Ready` pulse before supplying the next window. Sample gaps within a window are supported. The input lane order is the same as the HLS stream. The prediction is held until the next result and uses 1–5 in the same class order. Argmax uses the integrated scores.

The pulled GestureIntegration DFX partition uses a separate window-start and ready/valid handshake and zero-based class IDs. An adapter is required to use this six-port block inside that partition. The original HLS stream IP is also available in the shared catalog.

After HLS synthesis, run the following from the repository root to reproduce the standalone package. The first argument is the HLS synthesis work directory.

```bash
vivado -mode batch -source scripts/package_snn_classifier.tcl \
  -tclargs .build/snn-v3-0002-hls Vivado/ip/SNN_Classifier
```

## Build and verification

Run these commands from the component directory. The import script needs Python with NumPy. It regenerates the weight header and local test vectors from the validated archive without requantizing the supplied values.

```bash
cd VitisFiles/hls/SNN
source /tools/2026.1/Vitis/settings64.sh
python3 import_golden.py ~/Downloads/SNN_v3_0002_Validated_HLS_Golden.zip

work=../../../.build/snn-v3-0002-hls
vitis-run --mode hls --csim --config hls_config.cfg --work_dir "$work"
v++ --compile --mode hls --config hls_config.cfg --work_dir "$work"
vitis-run --mode hls --cosim --config hls_config.cfg --work_dir "$work" --hls.cosim.argv=--smoke
```

C-sim replays all 897 windows and compares each of the 4,485 raw output scores, each prediction and all 15 supplied encoder traces. The co-sim command above scores the first window from each mode and skips the remaining RTL transactions. Omit `--hls.cosim.argv=--smoke` for full replay. The vectors start at the normalized Q12 boundary. Raw-IMU-to-Q12 parity is a separate test.
