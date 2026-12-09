# EmbeddedFinalAssignment

PYNQ-Z2 IMU gesture recognition. Use **Vivado and Vitis 2025.2** with
Zynq-7000 device support. The source of truth is `VivadoFiles/`,
`VitisFiles/` and `PCFiles/`; generated workspaces are ignored.

## Repository layout

| Folder | Contents |
| --- | --- |
| `VivadoFiles/` | VHDL, constraints and block-design Tcl for the FPGA design |
| `VitisFiles/application/` | ARM application that streams IMU samples over UART |
| `VitisFiles/hls/` | Vitis HLS cores. The gesture build uses `imu_compensate`, `FIR_lowpass`, `IIR_lowpass`, `geometry_features`, `geometry_cnn`, `direct_cnn` (folder `CNN_direct`) and `SNNClassify` (folder `SNN`). Open `VitisFiles/hls` in Vitis to edit individual components. |
| `scripts/`, `setup.sh`, `setup.ps1` | Rebuild the Vivado project, HLS cores and Vitis workspace |
| `PCFiles/acquisition/` | Serial protocol decoder, recorders and viewers for IMU captures |
| `PCFiles/dataset/` | Calibration analysis, bit-exact compensator model, training-data generation |
| `CNN_geo/` | Geometric CNN: features, training script, selected model and FPGA fixed-point model |
| `PCFiles/matlab/` | MATLAB filter/sampling analysis, viewers and their result tables |
| `Data/` | Raw recordings (`<shape>/*.csv` + `.json`) and calibration sessions |
| `trainingData_mixed/` | Cached, preprocessed original recordings (output of `exportTrainingData.py`) |
| `AnalysisResults/` | Operational calibration and the plots/tables of its analysis run |
| `SNN/`, `CNN_direct/` | Fixed SNN training and HLS weight export, and direct-CNN training and experiments |

## Gesture recognition build

For the integrated FPGA/DFX/GUI application on Linux, run:

```bash
./setup.sh gesture all
```

This builds the seven HLS cores, recreates the GestureIntegration v2 block
designs from Tcl, implements all three DFX configurations, and exports the
GeoCNN boot XSA and all three matching partial binaries. It then builds
GestureCapture with those partials embedded.

Use `gesture vivado` to create the block designs without implementation,
`gesture hardware` to implement that project and export its bitstreams/XSA,
or `gesture software` to build the firmware from the exported hardware.
Choose fresh output paths to keep an existing project or Vitis workspace:

```bash
INTEGRATION_BUILD_DIR="$PWD/.build/gesture-demo/vivado" \
INTEGRATION_VITIS_DIR="$PWD/.build/gesture-demo/vitis" \
./setup.sh gesture all
```

The defaults are `Vivado/GestureIntegration_v2` and
`VitisFiles/GestureIntegration`. A separate Vivado output path also gets a
separate HLS repository. See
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
| `./setup.sh all` (or `quick`, an alias) | Full source-to-bitstream/XSA-to-ELF rebuild |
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

The PowerShell script supports the same modes as `setup.sh`: `all`, `quick`,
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
- `Vivado/GestureIntegration_v2/VivadoIntegration.xpr`: gesture inference integration project.
- `Vivado/HLS_v2/ip/`: exported HLS IP for gesture integration.
- `VitisFiles/GestureIntegration/GestureCapture/build/GestureCapture.elf`: gesture firmware with the three DFX partials.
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
the repository (no extra toolbox). It reads `Data/` and writes its tables to
`PCFiles/matlab/filter_specifications/`. The design coefficients and filter
sources are in `PCFiles/matlab/MatlabFilters/`; the HLS cores use
`VitisFiles/hls/FIR_coefficients.h` and `IIR_coefficients.h`.
`analyzeSamplingSelection.m` documents the choice of the 833 Hz mode,
`plotImuPipeline.m` plots the normalized network inputs, and
`viewGestureReconstructions.m` is an interactive trajectory browser.
Use only training/validation data for filter design and normalization;
keep test recordings separate.

## DataHandler preprocessing hardware

Open `Vivado/IMU_data_transmitter/Vivado.xpr` and the DataHandler block design.
The source is `VivadoFiles/DataHandler/DataHandler.tcl` (filter selector:
`VivadoFiles/DataHandler/filterSelector.tcl`).

DataFetcher (5.208 MHz) -> SampleCDC -> Compensation (HLS) -> FilterSelector
(raw, FIR or IIR, chosen by `sel`) -> Decimation -> Normalization -> NN buffer
(125 MHz processing clock). The raw logger remains connected directly to
DataFetcher.

All samples are packed AZ, AY, AX, GZ, GY, GX (MSB to LSB), signed 16 bits
per channel. Compensation and the HLS filters use 6 fractional bits on
all axes, in m/s^2 or deg/s. Normalization outputs 12 fractional bits.
Decimation retains valid sample indices 0,16,32,... (about 49 Hz).
The normalizer uses fixed per-axis Q6 means and Q20 gains. The deployment
profile in `VivadoFiles/DataHandler/Normalization.vhd` scales the recorded FIR and IIR
outputs to approximately ±6. Its fitted parameters are listed in
`AnalysisResults/imu_pipeline/normalizer_fit.csv`. For a train-only
standardization experiment, derive a separate set of constants:

```matlab
mu = mean(X_train,1);
sigma = std(X_train,0,1);
MU = round(mu * 2^6);
K = round((1 ./ sigma) * 2^20);
```

Set MU_AX through MU_GZ and K_AX through K_GZ on the Normalization
block. The datapath rounds and saturates its 16-bit output. No status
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
tests that the constants are current. The C simulation of the cores (`tb_FIR_lowpass.cpp`, `tb_IIR_lowpass.cpp`, vectors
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

The network core is the part that changes when the CNN is retrained, so it is the one that could become a reconfigurable
module (DFX is not set up yet). `CNN_geo/geometryCnnModel.py` is the bit-exact integer model of both cores and generates
their constants headers and the C simulation vectors:

```bash
python3 CNN_geo/geometryCnnModel.py                          # constants of CNN_geo/models/geometry_classifier.npz
python3 CNN_geo/geometryCnnModel.py --vectors <samples.npz>  # also the test vectors (format: see the script docstring)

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
two in `geometry_features`. The next window arrives after about 2.5 million clocks.
`setup.sh gesture` packages both cores for the GeoCNN boot configuration.

## Direct CNN on the FPGA (HLS)

`CNN_direct/` exports its selected 24:9 activation, 12:3 weight fixed-point
model and FIR validation vectors under `.build/direct_cnn_hls/`. The current
original-only holdout has 299 recordings; all are used for validation, with
no test subset. The checked-in HLS package still contains 150 vectors from
the previous split until regenerated. The exporter derives a conservative
MAC accumulator width for each layer from its quantized weights and bias,
using the full signed activation range. The standalone HLS core consumes one
147-sample signed-Q12 window (AX, AY, AZ, GX, GY, GZ) and returns a class ID.
It uses the exported normalization constants and squared-magnitude
operation; it is separate from the geometric CNN's Q6 trajectory pipeline.

The checked-in model package is in `VitisFiles/hls/CNN_direct/model/`, so a
clean checkout can run the HLS flow without the training dataset or checkpoint.
To retrain using the full validation holdout and regenerate the export:

```bash
python CNN_direct/cnn_mlp.py
python CNN_direct/direct_cnn_hls_export.py
IMU_BUILD_DIR="$PWD/.build" IMU_HLS_CORE=direct_cnn \
    vitis-run --mode hls --tcl scripts/setup_hls.tcl
```

The Tcl flow uses a complete `.build/direct_cnn_hls/` export when available;
otherwise it uses the checked-in model package.
The exporter writes its results under `.build/`; after confirming the export,
refresh `VitisFiles/hls/CNN_direct/model/` with `direct_cnn_constants.h`,
`validation_input_q12.txt`, and `validation_expected_fixed.txt` from that
directory.

The Tcl flow runs C simulation against the exported fixed-point predictions,
then synthesizes and exports the `direct_cnn` IP for the PYNQ-Z2. This is an
out-of-context core only; it is not yet connected to either Vivado block design
or the ARM application. The validation vectors establish reference agreement,
not independent test performance or full-range behavior.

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
model training and the selected geometric CNN.
