# EmbeddedFinalAssignment

PYNQ-Z2 IMU gesture recognition. Use **Vivado and Vitis 2025.2** with
Zynq-7000 device support. The source of truth is `VivadoFiles/`,
`VitisFiles/application/` and `PCFiles/`; generated workspaces are ignored.

## Setup (Linux and Windows)

Clone the repository and run from its root:

### Linux

```bash
./setup.sh quick
```

This imports all VHDL and XDC sources, recreates the block designs in
dependency order, generates the HDL wrapper, and creates/builds the
Vitis platform and standalone application from the checked-in XSA.

If the AMD tools are not on PATH, set their executable paths first:

```bash
export VIVADO=/path/to/2025.2/Vivado/bin/vivado
export VITIS=/path/to/2025.2/Vitis/bin/vitis
```

| Command | Result |
| --- | --- |
| `./setup.sh quick` | Recreate Vivado project and build Vitis using the checked-in XSA |
| `./setup.sh all` | Full source-to-bitstream/XSA-to-ELF rebuild |
| `./setup.sh vivado` | Recreate Vivado project only, ready for GUI editing |
| `./setup.sh hardware` | Recreate and build hardware, export new XSA |
| `./setup.sh software` | Create/build Vitis using the generated XSA if present, otherwise the checked-in XSA |

### Windows (PowerShell)

Run PowerShell from the repository root:

```powershell
.\setup.ps1 quick
```

If PowerShell blocks the script, allow scripts for this session only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

If Vivado and Vitis are not on `PATH`, provide their Windows executable paths:

```powershell
$env:VIVADO = "C:\Xilinx\2025.2\Vivado\bin\vivado.bat"
$env:VITIS = "C:\Xilinx\2025.2\Vitis\bin\vitis.bat"
.\setup.ps1 quick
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

Outputs are in `.build/` by default:

- `vivado/IMU.xpr`: open in Vivado to edit the block design.
- `IMU_data_transmitter_wrapper.xsa`: exported by the full hardware build.
- `vitis/`: open as a Vitis workspace (platform DataFetcher, application DataTransmitter).
- `vitis/DataTransmitter/build/DataTransmitter.elf`: compiled ARM application.

Existing projects are never deleted or overwritten. Use a new directory for
another clean build:

```bash
IMU_BUILD_DIR=.build/experiment ./setup.sh all
```

```powershell
$env:IMU_BUILD_DIR = "$PWD\.build\experiment"
.\setup.ps1 all
```

For software-only setup with a custom XSA, set `IMU_XSA` to its absolute path
before running the `software` mode.
Edit the tracked sources, not only the generated application copies.
After block-design edits, export updated Tcl and XSA files before sharing;
use a full build whenever hardware changes, not a stale checked-in XSA.

## Acquire IMU data

Connect the PYNQ-Z2 and IMU using the pin assignments in the XDC. Open the
generated Vitis workspace and launch DataTransmitter on hardware using the
generated launch configuration. Reset the acquisition logic if necessary.
Setup does not program the board automatically.

Install PC dependencies in a Python environment:

```bash
python3 -m pip install pyserial numpy matplotlib
python3 PCFiles/DataRecorder.py --port /dev/ttyUSB1
```

Default IMU ODR: 833 Hz (both sensors). The PC tools measure the effective
rate on startup and use it for sample timestamps; an unexpected rate is rejected.
The FPGA checks the sensor identity and configuration readback before streaming.
If readback fails, all LEDs light; check the IMU and reset with BTN0.
Default UART: 4 Mbaud, 8N1. The updated firmware and Python decoder must be
used together (19-byte packets with sequence and CRC16). Only one program
can open the serial port at a time.

Recorder keys: 1 idle hand, 2 square, 3 triangle, 4 circle, 5 stroke,
6 idle table, Q quit. Three-second captures are stored under `Data/833Hz/`; older high-rate recordings remain untouched.
incomplete captures are discarded. Use `DataVisualizer.py` for live
readings and `CSVVisualizer.py` to browse recordings.

## Filter analysis

Run `IMU_Filter_Analysis_Freehand.m` in MATLAB with Signal Processing Toolbox.
The default analysis input is `Data/833Hz/`. Start with `next_steps.txt` in the generated analysis output directory.
Use only training/validation data for filter design and normalization;
keep test recordings separate from the data directory used for design
(`IMU_DATA_DIR` can select that directory).

## DataHandler preprocessing hardware

Open the existing `Vivado/Vivado.xpr` and the DataHandler block design.
The source is `VivadoFiles/DataHandler.tcl`.

DataFetcher (5.208 MHz) -> SampleCDC -> Compensation -> HLS filter ->
Decimation -> Normalization -> future NN buffer (125 MHz processing clock).
The raw logger remains connected directly to DataFetcher. The HLS filter
is not available yet: the current internal connection is a temporary
compensated bypass, not an anti-aliased filtered path.

All samples are packed AZ, AY, AX, GZ, GY, GX (MSB to LSB), signed 16 bits
per channel. Compensation and the HLS filter use 6 fractional bits on
all axes, in m/s^2 or deg/s. Normalization outputs 12 fractional bits.
Decimation retains valid sample indices 0,16,32,... (about 49 Hz).
The normalizer uses fixed per-axis Q6 means and Q20 gains. The deployment
profile in `VivadoFiles/Normalization.vhd` scales the recorded FIR and IIR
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

Insert FIR_lowpass between Compensation and Decimation, connect the
same clock/reset, then wire out_data/out_valid to data_in/activate
and data_out/data_ready to Decimation data_in/activate.
A genuinely raw or compensated unfiltered comparison requires its own
sampling strategy to avoid aliasing.

## IMU calibration and gravity compensation (HLS)

`VitisFiles/hls/imu_compensate/` is a Vitis HLS block that applies the bias/scale calibration and the
causal gravity compensation from `analyzeCalibratedIMU.py` / `analyzeFilterSpecifications.m`.
It sits between `SampleCDC` and the FIR filters, in the 125 MHz `clk` domain, and uses the same
96-bit sample layout in and out (`AZ AY AX GZ GY GX`, int16 each).

| port | direction | meaning |
|---|---|---|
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
recorded gestures and stored in `calibration_operational.json` in the same folder.
Accelerometer calibration and strict online gyro bias tracking are unchanged.

The arithmetic is plain C++ in `imu_compensate.cpp`: calibrate, trailing-window
sums and gate, gyro bias, gravity propagate/correct, output. The gravity vector is renormalised
with one Newton step (`v * (3 - |v|^2) / 2`), so there is no square root and no divider; shifts
are plain floor shifts except where an output is rounded. The constants block in `imu_compensate.cpp` is generated:

```bash
# after every new calibration.json
python3 PCFiles/imu_compensator.py --calibration AnalysisResults/<run>/calibration.json \
    --vectors <raw recording.csv> --verify Data/calibration/<session>

# C simulation + synthesis (settings64.sh from the Vivado/Vitis install)
source <install>/Vitis/settings64.sh
IMU_BUILD_DIR="$PWD/.build" IMU_HLS_CORE=imu_compensate vitis-run --mode hls --tcl scripts/setup_hls.tcl
```

In the `DataHandler` block design, use the generated `.build/ip/imu_compensate` IP and use it in
place of the RTL module:

```tcl
create_bd_cell -type ip -vlnv xilinx.com:hls:imu_compensate:1.0 Compensation
connect_bd_net [get_bd_pins SampleCDC/data_out]   [get_bd_pins Compensation/data_in]
connect_bd_net [get_bd_pins SampleCDC/data_ready] [get_bd_pins Compensation/data_in_ap_vld]
connect_bd_net [get_bd_pins SampleCDC/rst_out]    [get_bd_pins Compensation/ap_rst]
connect_bd_net [get_bd_ports clk]                 [get_bd_pins Compensation/ap_clk]
connect_bd_net [get_bd_pins Compensation/data_out]        [get_bd_pins Decimation/data_in]
connect_bd_net [get_bd_pins Compensation/data_out_ap_vld] [get_bd_pins Decimation/activate]
```

`PCFiles/imu_compensator.py` is the bit-exact integer reference of the C++ (`--verify` compares it
with the floating-point estimator over a whole session). `test_data/` holds raw samples and the
expected outputs the C simulation replays.

### Final dataset preparation

Run from the repository root:

```bash
python3 PCFiles/prepareDataset.py
python3 PCFiles/generateSyntheticData.py
```

The curated `.build/dataset.npz` uses the operational calibration and actual fixed-point
compensator. Gestures with samples at or near the sensor measurement limit are
excluded from the derived dataset; the raw files remain intact. Context-only
near-limit captures and reconstructed legacy recordings are training-only.
The generator creates `.build/synthetic_dataset.npz` and `.build/dataset_split.json`
with a chronological 70/15/15 split per class on eligible genuine recordings.
Only clean genuine training parents are augmented. Both derived datasets contain
147 x 6 FIR and IIR Q6 inputs. The split is not independent by person or recording
campaign; do not interpret its results as cross-user generalization.

## O/A/S training dataset

Original (O), augmented (A), and independent synthetic (S) recordings remain
separate. A transforms one clean original training recording; S samples new
class-conditioned population motion, without an individual parent recording.
The active mixture uses 475 clean O, 2,000 A and 7,000 S; the original-only
validation set (299 recordings) is unchanged. The full A pool contains 4,000.
See [training workflow](PCFiles/TRAINING.md) for setup, regeneration,
model training and the selected 3,909-parameter geometry classifier.
