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

This imports all VHDL and XDC sources, recreates both block designs in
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
