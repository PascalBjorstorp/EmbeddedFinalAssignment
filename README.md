# EmbeddedFinalAssignment

PYNQ-Z2 IMU gesture recognition. Use **Vivado and Vitis 2025.2** with
Zynq-7000 device support. The source of truth is `VivadoFiles/`,
`VitisFiles/` and `PCFiles/`; generated workspaces are ignored.

## Repository layout

| Folder | Contents |
| --- | --- |
| `VivadoFiles/` | VHDL, constraints and block-design Tcl for the FPGA design |
| `VitisFiles/application/` | ARM application that streams IMU samples over UART |
| `VitisFiles/hls/` | Vitis HLS cores: `imu_compensate`, `FIR_lowpass`, `IIR_lowpass`, `geometry_features`, `geometry_cnn`, `temporal_cnn`, `direct_cnn` (folder `CNN_direct`). It is a Vitis workspace: open `VitisFiles/hls` and every core is an HLS component (`hls_config.cfg`, `vitis-comp.json`) with C simulation vectors, synthesis and IP packaging set up; build output goes to `<core>/<core>/` and is ignored. |
| `scripts/`, `setup.sh`, `setup.ps1` | Rebuild the Vivado project, HLS cores and Vitis workspace |
| `PCFiles/acquisition/` | Serial protocol decoder, recorders and viewers for IMU captures |
| `PCFiles/dataset/` | Calibration analysis, bit-exact compensator model, training-data generation |
| `CNN_geo/` | Geometric CNN: features, training script, selected model and FPGA fixed-point model |
| `PCFiles/matlab/` | MATLAB filter/sampling analysis, viewers and their result tables |
| `Data/` | Raw recordings (`<shape>/*.csv` + `.json`) and calibration sessions |
| `trainingData_mixed/` | Cached, preprocessed original recordings (output of `exportTrainingData.py`) |
| `AnalysisResults/` | Operational calibration and the plots/tables of its analysis run |
| `SNN/`, `CNN_direct/` | Fixed SNN training and HLS weight export, and direct-CNN training and HLS export |
| `CNN_temporal/` | Temporal CNN: training, selected model and its bit-exact fixed-point model |

## Gesture recognition build

For the integrated FPGA/DFX/GUI application on Linux, run:

```bash
./setup.sh gesture all
```

This exports the HLS cores, creates the complete block design from Tcl,
implements the static design with GeoCNN and the direct CNN and SNN as
reconfigurable modules (one child run each), exports the XSA and the three partial
bitstreams, and builds the ARM firmware. The build validates all three timing reports and DFX static compatibility. Every frame runs GeoCNN, the direct CNN
and the SNN on the Raw, FIR and IIR windows. An earlier board-tested build kept up with
the 49 Hz sample rate: one nine-class result per sample, at most one sample behind.

Use `gesture vivado` to create the block designs without implementation,
`gesture hardware` to implement that project and export its bitstreams/XSA,
or `gesture software` to build
the firmware from the exported hardware. All outputs are generated, not
tracked sources. Choose new output paths for an independent build:

```bash
INTEGRATION_BUILD_DIR="$PWD/Vivado/new_build" \
INTEGRATION_VITIS_DIR="$PWD/Vivado/new_build_vitis" \
./setup.sh gesture all
```

Both project paths must be fresh for an all-mode build. See
[Gesture integration](VivadoFiles/GestureIntegration/README.md) for Tcl
commands, the hardware interface and verification.

```bash
python3 -m pip install -r PCFiles/gui/requirements.txt
python3 PCFiles/gui/main.py
```

Select the UART port and record, or open a saved recording.

## Raw-data acquisition build (Linux and Windows)

Clone the repository and run from its root:

### Linux

```bash
./setup.sh all
```

This builds the three HLS cores, imports all VHDL and XDC sources, recreates
the block designs in dependency order, generates the HDL wrapper, builds the
bitstream and exports the XSA, then creates and builds the Vitis platform and
standalone application from that XSA.

If the AMD tools are not on PATH, set their executable paths first:

```bash
export VIVADO=/path/to/2025.2/Vivado/bin/vivado
export VITIS=/path/to/2025.2/Vitis/bin/vitis
```

| Command | Result |
| --- | --- |
| `./setup.sh all` | Full source-to-bitstream/XSA-to-ELF rebuild |
| `./setup.sh vivado` | Recreate the Vivado project only, ready for GUI editing |
| `./setup.sh hardware` | Recreate and build hardware, export a new XSA |
| `./setup.sh software` | Create/build Vitis from the XSA in `$IMU_BUILD_DIR` or the one named by `IMU_XSA` |
| `./setup.sh check` | Detect installed tools without building anything |

### Windows (PowerShell)

Run PowerShell from the repository root:

```powershell
.\setup.ps1 all
```

If PowerShell blocks the script, allow scripts for this session only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

If Vivado and Vitis are not on `PATH`, provide their Windows executable paths:

```powershell
$env:VIVADO = "C:\Xilinx\2025.2\Vivado\bin\vivado.bat"
$env:VITIS = "C:\Xilinx\2025.2\Vitis\bin\vitis.bat"
.\setup.ps1 all
```

The PowerShell script supports the same modes as `setup.sh`: `all`,
`vivado`, `hardware`, `software`, and `check`. For a separate build directory
or custom XSA, set `$env:IMU_BUILD_DIR` or `$env:IMU_XSA` before running it.

If Vitis fails with a CMake object-path length warning, use a short build
directory. If the hardware build already exported the XSA, reuse it for the
software-only build:

```powershell
$env:IMU_BUILD_DIR = "$env:USERPROFILE\imu-build-short"
$env:IMU_XSA = (Resolve-Path ".\.build\IMU_data_transmitter_wrapper.xsa").Path
.\setup.ps1 software
```

### Outputs

- `Vivado/IMU_data_transmitter/Vivado.xpr`: open in Vivado to edit the block designs. Setup refuses
  to run while this project folder exists; move that project to a backup first.
- `Vivado/GestureIntegration/VivadoIntegration.xpr`: gesture inference integration project.
- `Vivado/ip/`: exported HLS IP for gesture integration.
- `.build/` (or `IMU_BUILD_DIR`): HLS projects and IP (`ip/`), build logs,
  timing/utilization reports and the exported `IMU_data_transmitter_wrapper.xsa`.
- `.build/vitis/`: Vitis workspace (platform DataFetcher, application DataTransmitter).
- `.build/vitis/DataTransmitter/build/DataTransmitter.elf`: compiled ARM application.

An existing Vitis workspace is never overwritten; use a new directory for
another clean build:

```bash
IMU_BUILD_DIR=.build/experiment ./setup.sh all
```

```powershell
$env:IMU_BUILD_DIR = "$PWD\.build\experiment"
.\setup.ps1 all
```

Edit the tracked sources, not only the generated application copies.
After block-design edits, export updated Tcl files before sharing, and
rebuild the hardware (a stale XSA does not match the new design).

## Acquire IMU data

Connect the PYNQ-Z2 and IMU using the pin assignments in the XDC. Open the
generated Vitis workspace and launch DataTransmitter on hardware using the
generated launch configuration. Reset the acquisition logic if necessary.
Setup does not program the board automatically.

Install PC dependencies in a Python environment:

```bash
python3 -m pip install pyserial numpy matplotlib
python3 PCFiles/acquisition/DataRecorder.py --port /dev/ttyUSB1
```

Default IMU ODR: 833 Hz (both sensors). The PC tools measure the effective
rate on startup and use it for sample timestamps; an unexpected rate is rejected.
The FPGA checks the sensor identity and configuration readback before streaming.
If readback fails, all LEDs light; check the IMU and reset with BTN0.
Default UART: 4 Mbaud, 8N1. The updated firmware and Python decoder must be
used together (19-byte packets with sequence and CRC16). Only one program
can open the serial port at a time.

Use the raw mode (SW1/SW0 = 00). Recorder keys: 1 idle, 2 square, 3 triangle,
4 circle, 5 stroke, Esc cancel the batch, Q quit. Each capture (settle, before,
three-second gesture, after) is stored as `Data/<shape>/<shape>_<timestamp>.csv`
with a `.json` sidecar holding phases, rate and session; incomplete captures
are discarded. `--repetitions` sets the target number of accepted recordings
per shape (default 200). `CalibrationRecorder.py` records guided calibration
sessions under `Data/calibration/`. Use `DataVisualizer.py` for live readings
and `CSVVisualizer.py` to browse recordings.

## Filter analysis

Run `PCFiles/matlab/analyzeFilterSpecifications.m` in MATLAB from anywhere inside
the repository (no extra toolbox). It reads the continuous calibration session
and writes tables to `PCFiles/matlab/filter_specifications/continuous/`. The
Filter Designer sources are in `PCFiles/matlab/MatlabFilters/`. The deployed
coefficients are in `VitisFiles/hls/FIR_coefficients.h` and `IIR_coefficients.h`.
`analyzeSamplingSelection.m` documents the choice of the 833 Hz mode,
`plotImuPipeline.m` plots the normalized network inputs, and
`viewGestureReconstructions.m` is an interactive trajectory browser.
Use only training/validation data for filter design and normalization;
keep test recordings separate.

## DataHandler preprocessing hardware

Open `Vivado/IMU_data_transmitter/Vivado.xpr` and the DataHandler block design.
The source is `VivadoFiles/DataHandler/DataHandler.tcl` (filter selector:
`VivadoFiles/DataHandler/filterSelector.tcl`).

DataFetcher runs at 5.208 MHz and sends samples through SampleCDC. The
125 MHz acquisition path writes the raw bypass or the selected compensated
filter output to BRAM at full rate. The gesture project joins all three
streams and decimates them before windowing. The inference runner normalizes
the Direct CNN and SNN inputs.

All samples are packed AZ, AY, AX, GZ, GY, GX (MSB to LSB), signed 16 bits
per channel. Compensation and the HLS filters use 6 fractional bits on
all axes, in m/s^2 or deg/s. Normalization outputs 12 fractional bits.
Decimation retains valid sample indices 0,16,32,... (about 49 Hz).
The normalizer uses fixed per-axis Q6 means and Q20 gains. The deployment
profile in `VivadoFiles/DataHandler/Normalization.vhd` scales the recorded FIR and IIR
outputs to approximately ±6. Its fitted parameters are listed in
`AnalysisResults/imu_pipeline/normalizer_fit.csv`. The datapath rounds and saturates its 16-bit output. No status
or overflow ports are exported. The XPM FIFO full/empty and reset-busy
signals are used internally to control transfers.
A raw or compensated unfiltered comparison requires its own sampling
strategy to avoid aliasing.

`FIR_lowpass` and `IIR_lowpass` (`VitisFiles/hls/`) filter in fixed point and round to Q6. The exact filter is the one of
the MATLAB coefficients; the training data is made with it in double precision (`exportTrainingData.py` uses scipy
`lfilter` and the same rounding). The cores follow it closely: before the final rounding the FIR is off by at most
1.1e-10 LSB for any 16 bit input, the IIR by at most 1.3e-8 LSB on the worst input tried (full-scale square waves,
chirps, impulses, recordings), as much as the double precision cores they replaced (2e-11 and 2e-8 LSB). On all 1,008 recordings in
`Data/` (28.8 million outputs per filter) the training path and the fixed point filters give the same integer every time
(`python3 PCFiles/dataset/filterVectors.py --survey`). An output that lies within about 1e-8 (FIR: 1e-10) of a rounding tie can in
principle still differ.

`PCFiles/dataset/filterFixed.py` holds the bit-exact integer models of both cores and writes their constants (the
`generated` blocks in `FIR_lowpass.cpp` and `IIR_lowpass.cpp`, with the bit widths worked out from the coefficient
tables). Run it, and then `filterVectors.py`, after `FIR_coefficients.h` or `IIR_coefficients.h` change; `--check` only
tests that the constants are current. The C simulation of the cores (shared `VitisFiles/hls/tb_lowpass.cpp`, vectors
in `test_data/`) must match the models exactly, and `testDataHandler.py` (the reference of the XSim tests) uses the same
models.

```bash
python3 PCFiles/dataset/filterFixed.py
python3 PCFiles/dataset/filterVectors.py
```

Out of context at 8 ns (Vivado 2025.2, xc7z020, after place and route):

| Core | LUT | FF | DSP | BRAM tiles | Slack | Clocks per sample |
| --- | --- | --- | --- | --- | --- | --- |
| `FIR_lowpass` | 672 (1.3 %) | 1,127 (1.1 %) | 2 (0.9 %) | 1 (0.7 %) | +2.94 ns | about 880 |
| `IIR_lowpass` | 1,108 (2.1 %) | 1,688 (1.6 %) | 1 (0.5 %) | 0 | +1.43 ns | about 690 |

The double precision cores they replaced, through the same flow, needed 17 DSP each: the FIR 2,304 LUT, 3,296 FF,
2 BRAM tiles, +1.46 ns, 18,210 clocks per sample; the IIR 2,504 LUT, 3,368 FF, 2 BRAM tiles, +0.68 ns, 1,032 clocks per
sample. A sample arrives every 160,000 clocks, so both new cores run on one or two multipliers.

## IMU calibration and gravity compensation (HLS)

`VitisFiles/hls/imu_compensate/` is a Vitis HLS block that applies the bias/scale calibration and the
causal gravity compensation from `PCFiles/dataset/analyzeCalibratedIMU.py` /
`PCFiles/matlab/analyzeFilterSpecifications.m`.
It sits between `SampleCDC` and the FIR/IIR filters, in the 125 MHz `clk` domain, and uses the same
96-bit sample layout in and out (`AZ AY AX GZ GY GX`, int16 each).

| port | direction | meaning |
| --- | --- | --- |
| `data_in[95:0]` | in | raw sample from `SampleCDC/data_out` |
| `data_in_ap_vld` | in | one-clock strobe, `SampleCDC/data_ready` (the "activate") |
| `data_out[95:0]` | out | same layout: linear acceleration and bias-corrected rate, 1/64 (m/s^2 or deg/s) per LSB |
| `data_out_ap_vld` | out | one-clock strobe for the next stage (the "data_ready") |
| `status[1:0]`, `status_ap_vld` | out | bit 0 stationary gate open (diagnostic, not adaptive correction enable), bit 1 gyro bias tracking (valid together with `data_out`) |
| `ap_clk`, `ap_rst` | in | `clk` and `SampleCDC/rst_out` (active high) |

The core targets the PYNQ-Z2 (xc7z020) at 125 MHz. The HLS synthesis and implementation
reports in the build directory give the resource and timing results for the current version.

There is no output during the first second after reset while gravity is initialised.
The startup acceleration sum is rotated using bias-corrected gyro measurements and
normalized with prescaling and repeated Newton steps. Hold the sensor still when
possible; sustained linear acceleration remains indistinguishable from gravity. All timing (window, dwell counts, gains, gyro integration step) uses the measured
rate in `calibration.json` (783.6 Hz), not the nominal 833 Hz.

Gravity correction uses a Q15 confidence derived from the trailing gyro energy,
acceleration variance, mean acceleration norm, instantaneous acceleration norm,
and disagreement with the gyro-propagated direction. During the first 2.5 seconds,
the original quiet-state gate can restore full correction; thereafter a small
quiet-state recovery floor prevents permanent rejection. The correction time
constant is 0.20 s in reliably quiet conditions and 0.35 s otherwise, reducing
false gravity updates during motion while preserving startup recovery. The original stationary calibration is preserved in `calibration.json`. The current
operating gyro bias is refined using robust gravity endpoint consistency across
recorded gestures and stored in `calibration_operational.json` in the same folder
(`AnalysisResults/calibrated_20261207_142139/`).
Accelerometer calibration and strict online gyro bias tracking are unchanged.

The arithmetic is plain C++ in `imu_compensate.cpp`: calibrate, trailing-window
sums and gate, gyro bias, gravity propagate/correct, output. The gravity vector is renormalised
with one Newton step (`v * (3 - |v|^2) / 2`), so there is no square root and no divider; shifts
are plain floor shifts except where an output is rounded. The constants block in `imu_compensate.cpp` is generated:

```bash
# after every new calibration: regenerate the constants block, test vectors, and verify
python3 PCFiles/dataset/analyzeCalibratedIMU.py --session Data/calibration/<session>
python3 PCFiles/dataset/imu_compensator.py \
    --calibration AnalysisResults/<run>/calibration_operational.json \
    --vectors <raw recording.csv> --verify Data/calibration/<session>

# C simulation + synthesis (settings64.sh from the Vivado/Vitis install)
source <install>/Vitis/settings64.sh
IMU_BUILD_DIR="$PWD/.build" IMU_HLS_CORE=imu_compensate vitis-run --mode hls --tcl scripts/setup_hls.tcl
```

`setup.sh` builds this core automatically and `VivadoFiles/DataHandler/DataHandler.tcl` instantiates it as
`xilinx.com:hls:imu_compensate:1.0` between `SampleCDC` and `FilterSelector`.

`PCFiles/dataset/imu_compensator.py` is the bit-exact integer reference of the C++ (`--verify` compares it
with the floating-point estimator over a whole session). `test_data/` holds raw samples and the
expected outputs the C simulation replays.

## Geometric CNN on the FPGA (HLS)

The geometric CNN of `CNN_geo/` runs in fixed point as two HLS cores, joined by a stream of 66 feature words per window:

| Core | Does | Contains |
| --- | --- | --- |
| `VitisFiles/hls/geometry_features/` | 147-sample window stream of `imu_window` -> trajectory -> 66 shape features | the geometry: quaternion integration, arc-length resampling, chord features |
| `VitisFiles/hls/geometry_cnn/` | 66 features -> class of the window | only the network: standardisation, CNN and argmax (confirming a class over several windows is left to another block) |

The gesture project loads both cores together as the GeoCNN reconfigurable
module. `CNN_geo/geometryCnnModel.py` is their bit-exact reference and generates
their constants headers and C simulation vectors.

```bash
python3 CNN_geo/geometryCnnModel.py  # constants and C-simulation vectors

# C simulation (against the model) + synthesis + IP export, one core at a time
IMU_BUILD_DIR="$PWD/.build" IMU_HLS_CORE=geometry_features vitis-run --mode hls --tcl scripts/setup_hls.tcl
IMU_BUILD_DIR="$PWD/.build" IMU_HLS_CORE=geometry_cnn vitis-run --mode hls --tcl scripts/setup_hls.tcl
```

`geometry_features` is simulated on its own (66 features per window); `geometry_cnn` is simulated behind it, so its
simulation checks the whole chain: the class of 1,363 windows. Besides the recorded windows (input modes 0 to 2) the test
data holds directed windows (input mode 3): rest, full-scale and alternating inputs, a constant 1 g offset, a circle
longer than the 25 bit arc length, a fast spin and noise. Both cores need whole windows (147 and 66 words): if the
producer drops part of one, every later window is misaligned until the core is reset.

Out of context at 8 ns (Vivado 2025.2, xc7z020, after place and route):

| Core | LUT | FF | DSP | BRAM tiles | Critical path | Clocks per window |
| --- | --- | --- | --- | --- | --- | --- |
| `geometry_features` | 6,210 (11.7 %) | 7,239 (6.8 %) | 2 (0.9 %) | 6 (4.3 %) | 7.71 ns, met | about 13,400 |
| `geometry_cnn` | 1,433 (2.7 %) | 1,545 (1.5 %) | 1 (0.5 %) | 3 (2.1 %) | 6.77 ns, met | about 12,500 |

Both cores do their products on pipelined DSP48E1 multipliers that take a new product every clock: one in `geometry_cnn`,
two in `geometry_features`. The next window arrives after about 2.5 million clocks. The cores are not part of
`setup.sh` or the block design yet.

## Direct CNN on the FPGA (HLS)

`CNN_direct/` trains the 12-channel, temporal-style Direct CNN by default. It
retains the six normalized IMU axes and squared acceleration/gyroscope
magnitudes, and uses three strided convolutions followed by four average bins
and global max pooling. The model has 2,525 trainable parameters. Its exporter
folds BatchNorm, checks the floating-point reference against PyTorch, then
validates the 24:9 activation fixed-point implementation on the 299 FIR
validation windows. It starts with 12:3 weights and, if quantization changes a
prediction, tries 14:3, 16:3 and 18:3 weights, choosing the narrowest format
that matches all PyTorch predictions without saturation or accumulator
overflow. It derives conservative MAC accumulator widths from the quantized
weights and bias over the full signed activation range.
The standalone HLS interface remains one 147-sample signed-Q12 window
(AX, AY, AZ, GX, GY, GZ) in and a class ID out; it remains separate from the
geometric CNN's Q6 trajectory pipeline.

The currently checked-in HLS constants and vectors are for the former
two-layer model, so a clean checkout still builds that legacy implementation.
Run the exporter to validate the 12-channel checkpoint and write its constants
and C-simulation vectors directly into the tracked HLS model folder:

```bash
python CNN_direct/cnn_mlp.py
python CNN_direct/direct_cnn_hls_export.py
git status --short
IMU_BUILD_DIR="$PWD/.build" IMU_HLS_CORE=direct_cnn \
    vitis-run --mode hls --tcl scripts/setup_hls.tcl
```

The exporter defaults to `CNN_direct/results/strided_12_experiment/`. Its
fixed-point validation must pass before it replaces the tracked constants and
vectors; metadata remains in ignored `.build/direct_cnn_hls/`. Review the
tracked HLS model changes, then commit and push them if they are the intended
model version. The Tcl flow C-simulates against the exported predictions,
synthesizes the core, and exports the IP. The gesture project loads it as the
Direct CNN reconfigurable module.

## Temporal CNN on the FPGA (HLS)

`CNN_temporal/` is a compact CNN on the same normalized Q12 window as the direct CNN (AX AY AZ GX GY GZ, 147
samples): Conv1d 6->16 (kernel 7, stride 4), 16->16 (5, 2), 16->16 (5, 2), each BatchNorm + ReLU, then per channel four
average bins and the maximum (80 values) -> dense 5. About 62k multiply-accumulates. It is trained on the shared O/A/S
mixture with physical augmentation (random sensor rotation, speed, gain, noise; `PCFiles/dataset/physical_augment.py`).
On the 500 independent test recordings (`TestData/`) the selected model (seed chosen by validation loss) scores
97.8 % raw, 98.4 % FIR, 99.2 % IIR; three training seeds averaged 98.2 %. The direct CNN averaged 95.6 % (three seeds
without augmentation) and 96.8 % with the time-warp and gain augmentation it now uses.

```bash
python CNN_temporal/temporal_cnn.py               # train and report validation accuracy
python CNN_temporal/temporal_cnn_model.py         # HLS constants, vectors and integer validation
IMU_BUILD_DIR="$PWD/.build" IMU_HLS_CORE=temporal_cnn vitis-run --mode hls --tcl scripts/setup_hls.tcl
```

`temporal_cnn_model.py` is the bit-exact integer model of `VitisFiles/hls/temporal_cnn/temporal_cnn.cpp` (12-bit
weights, 14-bit activations, 40-bit accumulators; it checks that no accumulator can overflow for any input). The integer
model supplies the expected outputs for the 128 windows in the C-simulation bundle. The core exposes a
96-bit `samples` AXI stream and a 3-bit `predicted` result with `ap_vld`. It builds as a standalone HLS core. Four output channels are computed per clock on four shared DSPs: about 17,300 clocks per
window (csynth), against about 100,000 for the direct CNN.

## Training data and classifier

`PCFiles/dataset/exportTrainingData.py` caches the compensated, filtered and
normalized windows of every recording in `Data/` as `trainingData_mixed/`
(`dataset.npz` plus one archive per recording). Only the original data and the
calibration are needed for this step; raw files are never modified. Gestures
with samples at or near the sensor measurement limit are excluded from the
derived dataset, and reconstructed legacy recordings are training-only. The
split is not independent by person or recording campaign; do not interpret
its results as cross-user generalization.

### O/A/S training dataset

Original (O), augmented (A), and independent synthetic (S) recordings remain
separate. A transforms one clean original training recording; S samples new
class-conditioned population motion, without an individual parent recording.
The active mixture uses 475 clean O, 4,000 A and 2,100 S (1/6, 2/3, 1/6 sampling fractions); the original-only
validation set (299 recordings) is unchanged. The pinned release is downloaded
automatically on first retraining.
See [training workflow](PCFiles/TRAINING.md) for setup,
model training and the selected geometric CNN. See also the coworker's [paired SNN training tools](SNN_v2_Paired_Training_Scripts/README.md).
