# Gesture integration

The gesture project lives under `Vivado/GestureIntegration_v2/` and uses `Vivado/HLS_v2/ip/` by default. The original acquisition project remains under `Vivado/IMU_data_transmitter/`. Both use the shared RTL in `VivadoFiles/`.

## Build

On Linux, `./setup.sh gesture all` packages seven HLS cores and builds the three
DFX hardware configurations and matching firmware. The current v2 hardware was
built with Vivado/Vitis 2026.1.
Open `Vivado/GestureIntegration_v2/VivadoIntegration.xpr` and
`VitisFiles/GestureIntegration/` in their respective tools.

With the HLS IP exported in `Vivado/HLS_v2/ip/`, the direct commands are:

```bash
vivado -mode batch -source scripts/setup_integration_vivado.tcl -tclargs 0
vivado -mode batch -source scripts/build_integration_hardware.tcl
vitis -s scripts/setup_integration_vitis.py
```

Use fresh `INTEGRATION_BUILD_DIR` and `INTEGRATION_VITIS_DIR` paths for an
independent build. `GESTURE_HLS_DIR` selects the HLS output directory when using
`setup.sh`. `INTEGRATION_IP_DIR` selects an exported IP repository when running the
Vivado Tcl directly. Hardware export writes `GestureIntegration.xsa`,
`geo.bin`, `direct.bin`, and `snn.bin` to the same hardware directory, and
the Vitis script embeds those three binaries in GestureCapture.

## Block designs

The top-level GestureIntegration BD connects six static containers and one reconfigurable container:

- IMU_Data_fetcher (shared with the original project)
- DataHandler_parallel (CDC, compensation, FIR/IIR, synchronization, decimation)
- bramHandling_gesture (sample/result writers and write-priority arbiter sharing one dual-port BRAM)
- Inference (separate frame/DFX scheduler and network runner with the three `imu_window` blocks and the normalizer)
- ps_side_gesture (PS, AXI BRAM controller, reset)
- DFX (AMD DFX Controller, ICAP arbiter, configuration control and isolation)
- NeuralNetwork_0 (DFX enabled; initial RM GeoCNN)

Constants and reset OR use inline HDL. The scheduler is connected to the commit events of the circular buffer and the real GeoCNN RM; the network runner takes the same samples as the BRAM writer into its windows. The scheduler remains disarmed until the PS provisions the available real partial bitstreams. No fabricated classifications or reconfiguration acknowledgements are generated.

`NeuralNetwork/GeoCNN.tcl` creates the boot RM using the HLS feature extractor and classifier. `NeuralNetwork/Direct_CNN.tcl` and `NeuralNetwork/SNN.tcl` create the other two RMs. All three expose the same 96-bit ready/valid input stream, class code, result-valid pulse, clock and active-low reset. The SNN uses `snn_class_index.vhd` to translate its 1–5 labels to 0–4. The reset stays asserted until `dfx_control` reports that the partition is coupled through `cfg_ready`.

`impl_1` builds the GeoCNN boot configuration (`config_0`). Its child runs
`impl_direct` and `impl_snn` build `config_direct` and `config_snn` for the
same `GestureIntegration_i/NeuralNetwork_0` partition. The floorplan in
`NeuralNetwork/floorplan.xdc` reserves the bottom-right clock region X1Y0
with reset after reconfiguration and snapping. X1Y1 remains available to static ICAP logic.

## Acquisition contract

One shared compensated input, FIR and IIR operating continuously, `DataHandler/filter_sync.vhd` joins the outputs, followed by the existing parameterized `Decimation.vhd` and `bramHandling/bram_writer.vhd` (320-bit input, 256 slots), common 16x decimation. First retained compensated sample index 0; then 16, 32, etc. Filter delays are causal and are not shifted.

AXI base `0x40000000`, 16 KiB aperture, same 125 MHz clock for both BRAM ports. PS reads; PL writes. Header is 64 bytes. Ring holds 256 tuples, each 40 bytes. All words are 32-bit little-endian.

| Offset | Value |
|---|---|
| 0 | Committed tuple count (uint32, modulo 2^32) |
| 4 | Fault word, always 0 (kept so the PS layout is unchanged) |
| 8 | Format magic 0x494D5531 |
| 12 | Capacity 256 |
| 64 + 40*(sequence % 256) | Compensated source index |
| slot + 4 | Raw Q6 (3 words) |
| slot + 16 | FIR Q6 (3 words) |
| slot + 28 | IIR Q6 (3 words) |

Per mode: word 0 GX/GY, word 1 GZ/AX, word 2 AY/AZ (low/high halves). PS converts to AX AY AZ GX GY GZ. Source index excludes compensation warm-up. Oldest slot is conservatively reserved by the PS reader; it checks count and fault before/after a read. Reset invalidates history. Acquisition is static and outside the reconfigurable partition.

## Tests

`PCFiles/dataset/testCapture.py` replays recorded ADC samples through the actual generated compensation/FIR/IIR RTL and BRAM model. It checks all three outputs and the committed memory tuples.

```bash
python3 -B PCFiles/dataset/testCapture.py --vivado "$VIVADO"
cc -std=c11 -Wall -Wextra -Werror -IVitisFiles/application -IVitisFiles/application/GestureCapture VitisFiles/application/GestureCapture/tests/test_reader.c -o /tmp/capture_reader_test
/tmp/capture_reader_test
```

`tb_capture_chain.vhd` tests asynchronous arrival ordering, decimation, wrap and the header after reset (XSim). The PS application streams binary samples and predictions at 4 Mbaud, 8N1. It does not run inference or perform individual DFX reconfigurations. The complete firmware provisions the DFX tables at boot; the PC stores the recording.


## Inference contract

`inference_scheduler.vhd` selects a fixed frame endpoint, alternates the network order, requests DFX, flags late samples and publishes all nine results. `network_runner.vhd` executes the three filters for one loaded network, with window readout and normalization. Both are separate RTL cells inside Inference.bd. The scheduler issues run_start and run_normalize. The runner returns run_done with nine class bits (three per filter, Raw/FIR/IIR). The network is free running, so there is no start or idle handshake with it.

The windows are three instances of `imu_window` (`Inference/window.vhd`, one per filter) inside the runner. They take the Raw, FIR and IIR parts of the 320-bit sample word that also goes to the BRAM writer (stride 1, 147 samples, 512-sample buffer). Every window is read once per network of the frame (`NETWORKS`: three, one in the GeoCNN-only test) and then slides on by one sample, so every network sees the same window. The scheduler holds the windows in reset until DFX is ready and starts them at the first commit after that: the first window ends 147 samples after it (about 3 s), later ones one sample after the window before, and `result_sequence` is the same commit-based index as before. The BRAM is no longer read by the PL: the PS has it for the UART stream, the result ring is written to it.


One transaction = one chronological window of 147 samples, on a 96-bit ready/valid interface (GX GY GZ AX AY AZ, low to high). The static FSM sends exactly 147 accepted samples, then waits for one three-bit class (0–4). No model or filter identity enters the NN. Each active network always executes Raw, FIR, IIR in that order. Geometry receives Q6; Direct CNN and SNN receive Q12 from the existing normalizer. The initial RM is GeoCNN. Across frames the scheduler alternates Geo→Direct→SNN and SNN→Direct→Geo, requiring two configuration requests per frame. All nine results use the same snapshotted committed window end, and publish together in fixed model-major/filter-minor order. The late flag marks a new sample arriving before inference finishes. Acquisition retains priority on BRAM port B, and the PS reads port A independently.

The XSim test `sim/tb_inference_scheduler.vhd` exercises the scheduler, network runner with its windows, writer, arbiter and normalizer with a RAM model and a simulated RM/DFX handshake, including samples before arming, window sliding, concurrent writes, PS reads, and backpressure. It does not measure actual NN or DFX latency. `sim/tb_window.vhd` tests `imu_window` alone (stride, passes, full buffer, output stalls).

```bash
export PATH=<Vivado>/bin:$PATH
xvhdl -2008 VivadoFiles/Inference/window.vhd VivadoFiles/DataHandler/Normalization.vhd VivadoFiles/bramHandling/bram_writer.vhd VivadoFiles/bramHandling/bram_arbiter.vhd VivadoFiles/Inference/network_runner.vhd VivadoFiles/Inference/inference_scheduler.vhd VivadoFiles/DFX/dfx_control.vhd VivadoFiles/sim/tb_inference_scheduler.vhd VivadoFiles/sim/tb_window.vhd
xelab -debug off tb_inference_scheduler -s inference && xsim inference -runall
xelab -debug off tb_window -s window && xsim window -runall
```

## Result ring and PC communication

The existing BRAM writer is instantiated a second time for results. Both rings fit in the original 16 KiB BRAM aperture. Port B prioritizes acquisition writes, then result writes; the PS uses port A.

Result region starts at byte 10304 (0x2840), immediately after the sample region. The same four-word header holds committed result count, fault, format magic and capacity. Each of the 256 result slots contains two 32-bit words:

- 10320 + 8*(result_ordinal % 256): window-end sample sequence.
- Next word: nine three-bit classes, model-major and filter-minor. Bits 27..31: frame valid, sticky deadline miss, fault, busy, enabled/ready.

Result count advances only after both words are written. The result ordinal is independent of the window-end sequence. Firmware checks both ring counters before/after each read and detects overwrites/resets. The fault words stay 0.

UART packets: sync bytes D3 91, type (1 sample, 2 result, 3 reset, 4 fault), little-endian uint32 sequence, payload and CRC16/CCITT-FALSE (init FFFF). Sample packets are 49 bytes (source index + 18 signed Q6 channels in Raw/FIR/IIR and AX/AY/AZ/GX/GY/GZ order). All other packets are 13 bytes (one uint32 payload). Result payload is the packed status/class word; reset payload is next result ordinal; fault payload encodes the source and code.

Launch `PCFiles/gui/main.py`, use Start Recording, select the UART device and duration (default 10 s). The PC first collects 146 actual history samples, then the requested duration at the measured decimated rate. It waits for the final matching nine-class result, rejects sequence gaps, faults, resets and CRC errors, and saves through the existing NPZ replay format. Acquisition and inference continue independently of the recording dialog. The firmware does not yet transmit hardware model IDs or calibration constants; those are not claimed as verified in the recording metadata. GeoCNN-only on-board UART, repeated DFX reload and stationary inference have passed; full three-RM switching is pending.

## Verification

The previous hardware build with the acquisition handshake passed 125 MHz
timing (WNS +0.267 ns, WHS +0.050 ns), burst-input simulation (848 raw
inputs, 64 complete filtered tuples, 4 decimated commits), and a ten-second
stationary board recording (490 windows, 1,470 bit-exact classifications,
no stream faults or missed deadlines).

The direct-register fetcher can deliver irregular or duplicate readouts.
The existing FPGA FIFO serializes the filter transactions and detects
overflow; the permanent sensor-internal FIFO acquisition is not implemented.

## DFX infrastructure

The static DFX.bd uses AMD DFX Controller v1.0 and ICAP arbiter v1.0, as in Assignment 2. A single virtual socket has three hardware trigger entries: GeoCNN=0, Direct CNN=1, SNN=2. The IP reads the bitstream from DDR via HP0 and drives ICAPE2 X32 at PS FCLK0 (100 MHz). Control and data acquisition remain at 125 MHz. PS GP0 accesses the configuration registers at 0x40020000 and the one-bit arm register at 0x40030000; the sample/result BRAM map is unchanged.

`dfx_control.vhd` isolates the partition before raising a trigger, observes the VSM decouple assertion, and waits for deasserted decouple and released module reset before returning cfg_done. While the partition is not coupled, `dfx_control.vhd` also holds `cfg_ready` low, which resets the network, and blocks the network's ready and result_valid from the runner. A capture reset does not reload a network: the scheduler's model register is not reset, it follows the RM that is loaded.

The firmware embeds the matching partial binaries as little-endian configuration
words in DDR. Startup selects ICAP, flushes caches, programs and reads back
the DFX tables, verifies the initial GeoCNN slot, and arms the static PL.
GestureCapture provisions all three RMs before arming the scheduler.

The XSim test includes the real control FSM and a simulated VSM. It checks four
switches, 2,646 sample transfers and the result ring. The current v2 routes
met 125 MHz timing, and both child configurations passed Vivado PR verification.

## Three-network board bring-up

Connect JTAG, UART (usually `/dev/ttyUSB1`), and the IMU. Launch GestureCapture
in Vitis with the full GeoCNN bitstream from the matching XSA. Open the PC GUI,
start a recording and keep the IMU still during the initial 146-sample prehistory.
Check for **9/9 streams** and verify that the deadline flag stays clear.
