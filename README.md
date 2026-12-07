# EmbeddedFinalAssignment

PYNQ-Z2 IMU gesture recognition. Use **Vivado and Vitis 2025.2** with
Zynq-7000 device support. The source of truth is `VivadoFiles/`,
`VitisFiles/application/` and `PCFiles/`; generated workspaces are ignored.

## Setup (Linux)

Clone the repository and run from its root:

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

Outputs are in `.build/` by default:

- `vivado/IMU.xpr`: open in Vivado to edit the block design.
- `IMU_data_transmitter_wrapper.xsa`: exported by the full hardware build.
- `vitis/`: open as a Vitis workspace (platform DataFetcher, application DataTransmitter).
- `vitis/DataTransmitter/build/DataTransmitter.elf`: compiled ARM application.

Existing projects are never deleted or overwritten. Use a new directory,
e.g. `IMU_BUILD_DIR=.build/experiment ./setup.sh all`, for another clean build.
For software-only setup with a custom XSA, set `IMU_XSA=/absolute/path/design.xsa`.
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
