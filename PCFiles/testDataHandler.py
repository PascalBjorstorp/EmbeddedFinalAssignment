#!/usr/bin/env python3
"""Generate reference vectors for a real recording and run the actual DataHandler BD in XSim."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from imu_compensator import Compensator, derive, GENERATED, emit_constants

ROOT = Path(__file__).resolve().parents[1]
HLS = ROOT / "VitisFiles/hls"
DEFAULT_DATA = ROOT / "Data/calibration/session_20261207_133712_850869/gesture/filter_circle_01/filter_circle_01_20261207_140304_864399.csv"
DEFAULT_CAL = ROOT / "AnalysisResults/calibrated_20261207_142139/calibration_operational.json"


def coefficients(filename, name):
    text = (HLS / filename).read_text()
    body = re.search(r"\b" + name + r"\s*\[[^;=]+\]\s*=\s*\{(.*?)\};", text, re.S)[1]
    return [float(v) for v in re.findall(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", body)]


def pack(values):
    return "".join(f"{int(v) & 0xffff:04X}" for v in reversed([*values[3:], *values[:3]]))


def quantize(x):
    whole = int(x)
    frac = x - whole
    return max(-32768, min(32767, whole + (frac >= .5) - (frac <= -.5)))


def norm(values):
    # Current BD defaults: MU=0, K=2^20, Q6 -> Q12.
    return [max(-32768, min(32767, x * 64)) for x in values]


def calibration_constants(calibration):
    c = derive(json.loads(calibration.read_text()))
    source = HLS / "imu_compensate/imu_compensate.cpp"
    with tempfile.TemporaryDirectory() as d:
        copy = Path(d) / source.name
        shutil.copyfile(source, copy)
        emit_constants(copy, c, calibration.name)
        def constants(path):
            block = GENERATED.search(path.read_text())[0]
            return re.findall(r"(?m)^[^/\n]*\b(?:constexpr|static const)\b[^;]+;", block)
        expected = constants(source)
        if not expected or constants(copy) != expected:
            raise ValueError("Calibration constants do not match imu_compensate.cpp")
    return c


def vectors(dataset, calibration, out, limit):
    c = calibration_constants(calibration)
    model = Compensator(c)
    b = coefficients("FIR_coefficients.h", "B")
    num = coefficients("IIR_coefficients.h", "NUM")
    den = coefficients("IIR_coefficients.h", "DEN")
    assert len(b) == 261 and len(num) == len(den) == 21
    hist = [[0] * len(b) for _ in range(6)]
    z1 = [[0.] * 3 for _ in range(6)]
    z2 = [[0.] * 3 for _ in range(6)]
    head = 0
    count = 0
    total = 0
    path = out / "pipeline_vectors.txt"
    with dataset.open() as src, path.open("w") as dst:
        reader = csv.reader(src)
        next(reader)
        for row in reader:
            if limit and total >= limit:
                break
            raw = [int(float(x)) for x in row[1:]]
            if len(raw) != 6:
                raise ValueError("Expected timestamp, AX, AY, AZ, GX, GY, GZ")
            result = model.sample(tuple(raw))
            fir = iir = [0] * 6
            valid = int(result is not None)
            retain = int(valid and count % 16 == 0)
            if result is not None:
                fir, iir = [], []
                for ch, value in enumerate(result[0]):
                    h = hist[ch]
                    h[head] = value
                    # Match the symmetric FIR's exact accumulation order.
                    acc = 0.
                    for k in range(len(b)//2):
                        acc += b[k] * (h[(head-k) % len(b)] + h[(head-(len(b)-1-k)) % len(b)])
                    fir.append(quantize(acc + b[len(b)//2] * h[(head-len(b)//2) % len(b)]))
                    y = float(value)
                    for section in range(3):
                        row_id = 2*section+1
                        scaled = y * num[3*(row_id-1)]
                        y = num[3*row_id]*scaled + z1[ch][section]
                        z1[ch][section] = num[3*row_id+1]*scaled - den[3*row_id+1]*y + z2[ch][section]
                        z2[ch][section] = num[3*row_id+2]*scaled - den[3*row_id+2]*y
                    iir.append(quantize(y * num[-3]))
                head = (head + 1) % len(b)
                count += 1
            dst.write(f"{pack(raw)} {valid} {retain} {pack(fir)} {pack(iir)} {pack(norm(fir))} {pack(norm(iir))}\n")
            total += 1
    if count == 0:
        raise ValueError("Recording must extend beyond the compensation warm-up")
    print(f"Reference: {total} raw inputs, {count} filtered samples per filter, {(count+15)//16} NN samples per filter", flush=True)
    return path


def simulate(out, vivado):
    """Compile the actual BD variants and HLS Verilog using Vivado's XSim libraries."""
    executable = shutil.which(vivado) or vivado
    bin_dir = Path(executable).resolve().parent
    if not (bin_dir / "xvhdl").is_file() and not (bin_dir / "xvhdl.bat").is_file():
        raise FileNotFoundError("Set --vivado to the Vivado executable in its bin directory")

    bd = ROOT / "Vivado/Vivado.gen/sources_1/bd/IMU_data_transmitter/bd"
    d, b = bd / "DataHandler_inst_0", bd / "bramHandling_inst_0"
    ip = out.parent / "ip"
    run = out / "xsim"
    run.mkdir(exist_ok=True)
    if (run / "xsim.dir").exists():
        shutil.rmtree(run / "xsim.dir")
    shutil.copyfile(out / "pipeline_vectors.txt", run / "pipeline_vectors.txt")
    for path in ip.glob("*/hdl/verilog/*.dat"):
        shutil.copyfile(path, run / path.name)

    def invoke(tool, args, log_name):
        cmd = next((p for p in (bin_dir / tool, bin_dir / (tool + ".bat"),
                               bin_dir / (tool + ".exe")) if p.is_file()), None)
        if cmd is None:
            raise FileNotFoundError(tool)
        with (run / log_name).open("w") as log:
            proc = subprocess.Popen([str(cmd), *map(str, args)], cwd=run,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:
                log.write(line)
                log.flush()
                if tool == "xsim" and any(x in line for x in ("Replayed ", "PASS:", "Failure:", "ERROR:")):
                    print(line, end="", flush=True)
            code = proc.wait()
        if code:
            raise RuntimeError(f"{tool} exited with {code}; see {run / log_name}")

    rtl = ROOT / "VivadoFiles"
    vhdl = [rtl / (f + ".vhd") for f in
            ("imu_sample_cdc", "Decimation", "Normalization", "MUX_3_to_1", "bram_writer")]
    vhdl += sorted(d.glob("ip/*/hdl/ip/*/sim/*.vhd"))
    vhdl += sorted(d.glob("ip/*/sim/*.vhd")) + sorted(b.glob("ip/*/sim/*.vhd"))
    vhdl += [d / "sim/DataHandler_inst_0.vhd", b / "sim/bramHandling_inst_0.vhd",
             rtl / "sim/tb_datahandler.vhd"]
    verilog = sorted(ip.glob("*/hdl/verilog/*.v"))
    if not verilog:
        raise FileNotFoundError("Build the HLS IPs and Vivado project with setup.sh vivado first")
    verilog += sorted(b.glob("ip/*/sim/*.v")) + [bin_dir.parent / "data/verilog/src/glbl.v"]
    # The generated filter VHDL scalar/vector interfaces do not bind in XSim.
    # Their equivalent exported Verilog RTL binds correctly.
    invoke("xvhdl", ["-2008", *vhdl], "compile_vhdl.log")
    invoke("xvlog", verilog, "compile_verilog.log")
    libraries = ["xpm", "unisims_ver", "unisim", "unimacro_ver", "secureip",
                 "blk_mem_gen_v8_4_12", "floating_point_v7_1_21"]
    invoke("xelab", ["-debug", "off", "-mt", "2",
                    *[arg for lib in libraries for arg in ("-L", lib)],
                    "work.tb_datahandler", "work.glbl", "-s", "datahandler_sim"], "elaborate.log")
    print("Actual DataHandler and BRAM RTL elaborated", flush=True)
    invoke("xsim", ["datahandler_sim", "-runall"], "replay.log")
    log = (run / "replay.log").read_text()
    if "all BRAM readbacks matched" not in log or "Failure:" in log or "ERROR:" in log:
        raise RuntimeError(f"End-to-end simulation did not pass; see {run / 'replay.log'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, nargs="?", default=DEFAULT_DATA)
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CAL)
    parser.add_argument("--samples", type=int, default=0, help="Limit inputs; 0 replays the full recording")
    parser.add_argument("--vectors-only", action="store_true")
    parser.add_argument("--vivado", default=os.environ.get("VIVADO", "vivado"))
    args = parser.parse_args()
    build = Path(os.environ.get("IMU_BUILD_DIR", ROOT / ".build")).resolve()
    out = build / "simulation"
    out.mkdir(parents=True, exist_ok=True)
    vectors(args.dataset, args.calibration, out, args.samples)
    if not args.vectors_only:
        simulate(out, args.vivado)


if __name__ == "__main__":
    main()
