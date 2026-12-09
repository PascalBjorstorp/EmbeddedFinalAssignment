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
from xml.etree import ElementTree

from imu_compensator import Compensator, derive, GENERATED, emit_constants
from imu_hardware_settings import DEFAULT_PROJECT, hardware_settings

ROOT = Path(__file__).resolve().parents[2]
HLS = ROOT / "VitisFiles/hls"
DEFAULT_DATA = ROOT / "Data/calibration/session_20261207_133712_850869/gesture/filter_circle_01/filter_circle_01_20261207_140304_864399.csv"
DEFAULT_CAL = ROOT / "AnalysisResults/calibrated_20261207_142139/calibration_operational.json"


def coefficients(filename, name):
    text = (HLS / filename).read_text()
    body = re.search(r"\b" + name + r"\s*\[[^;=]+\]\s*=\s*\{(.*?)\};", text, re.S)[1]
    return [float(v) for v in re.findall(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", body)]


def pack(values):
    return "".join(f"{int(v) & 0xffff:04X}" for v in reversed([*values[3:], *values[:3]]))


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
    from filterFixed import fir_filter, iir_filter  # filterFixed imports this module, so not at the top
    c = calibration_constants(calibration)
    decimation, _, _, _ = hardware_settings()
    model = Compensator(c)
    raws, compensated = [], []
    with dataset.open() as src:
        reader = csv.reader(src)
        next(reader)
        for row in reader:
            if limit and len(raws) >= limit:
                break
            raw = [int(float(x)) for x in row[1:]]
            if len(raw) != 6:
                raise ValueError("Expected timestamp, AX, AY, AZ, GX, GY, GZ")
            result = model.sample(tuple(raw))
            raws.append(raw)
            compensated.append(None if result is None else [int(v) for v in result[0]])
    lanes = list(zip(*[values for values in compensated if values is not None]))
    if not lanes:
        raise ValueError("Recording must extend beyond the compensation warm-up")
    # The FIR and IIR cores see only the valid compensated samples. Their fixed point arithmetic is filterFixed.py.
    fir_lanes = [fir_filter(lane) for lane in lanes]
    iir_lanes = [iir_filter(lane) for lane in lanes]
    count = 0
    total = 0
    path = out / "pipeline_vectors.txt"
    with path.open("w") as dst:
        for raw, result in zip(raws, compensated):
            fir = iir = [0] * 6
            valid = int(result is not None)
            retain = int(valid and count % decimation == 0)
            if result is not None:
                fir = [lane[count] for lane in fir_lanes]
                iir = [lane[count] for lane in iir_lanes]
                count += 1
            compensated_word = result if result is not None else [0]*6
            dst.write(f"{pack(raw)} {valid} {pack(fir)} {pack(iir)} {retain} {pack(compensated_word)}\n")
            total += 1
    print(f"Reference: {total} raw inputs, {count} filtered samples per filter, "
          f"{(count+decimation-1)//decimation} gesture capture tuples", flush=True)
    return path


def acquisition_cores(project):
    repositories = [
        Path(option.attrib["Val"].replace("$PPRDIR", str(project.parent)))
        for option in ElementTree.parse(project).iter("Option")
        if option.get("Name") == "IPRepoPath"
    ]
    cores = []
    for name in ("imu_compensate", "FIR_lowpass", "IIR_lowpass"):
        matches = [repo / name for repo in repositories if (repo / name / "component.xml").is_file()]
        if len(matches) != 1:
            raise ValueError(f"Expected one exported {name} core in {project}")
        cores.append(matches[0] / "hdl/verilog")
    return cores


def simulate(out, vivado, project=DEFAULT_PROJECT):
    """Compile the actual BD variants and HLS Verilog using Vivado's XSim libraries."""
    executable = shutil.which(vivado) or vivado
    bin_dir = Path(executable).resolve().parent
    if not (bin_dir / "xvhdl").is_file() and not (bin_dir / "xvhdl.bat").is_file():
        raise FileNotFoundError("Set --vivado to the Vivado executable in its bin directory")

    bd = project.parent / f"{project.stem}.gen/sources_1/bd/IMU_data_transmitter/bd"
    d, b = bd / "DataHandler_inst_0", bd / "bramHandling_inst_0"
    cores = acquisition_cores(project)
    run = out / "xsim"
    run.mkdir(exist_ok=True)
    if (run / "xsim.dir").exists():
        shutil.rmtree(run / "xsim.dir")
    shutil.copyfile(out / "pipeline_vectors.txt", run / "pipeline_vectors.txt")
    for core in cores:
        for path in core.glob("*.dat"):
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
    vhdl = [rtl / name for name in
            ("DataHandler/imu_sample_cdc.vhd", "DataHandler/MUX_3_to_1.vhd", "bramHandling/bram_writer.vhd")]
    vhdl += sorted(d.glob("ip/*/hdl/ip/*/sim/*.vhd"))
    vhdl += sorted(d.glob("ip/*/sim/*.vhd")) + sorted(b.glob("ip/*/sim/*.vhd"))
    vhdl += [d / "sim/DataHandler_inst_0.vhd", b / "sim/bramHandling_inst_0.vhd",
             rtl / "sim/tb_datahandler.vhd"]
    verilog = sorted(path for core in cores for path in core.glob("*.v"))
    if not verilog:
        raise FileNotFoundError(f"No HLS Verilog in the repositories registered by {project}")
    verilog += sorted(d.glob("ip/*/sim/*.v")) + sorted(b.glob("ip/*/sim/*.v"))
    verilog += [bin_dir.parent / "data/verilog/src/glbl.v"]
    # The generated filter VHDL scalar/vector interfaces do not bind in XSim.
    # Their equivalent exported Verilog RTL binds correctly.
    invoke("xvhdl", ["-2008", *vhdl], "compile_vhdl.log")
    invoke("xvlog", verilog, "compile_verilog.log")
    libraries = ["xpm", "unisims_ver", "unisim", "unimacro_ver", "secureip"]
    for source in [*vhdl, *verilog]:
        used = re.findall(r"\b(?:blk_mem_gen|floating_point|xlconstant)_v\d+_\d+_\d+(?=\b|_)",
                          source.read_text(errors="replace"), re.I)
        for library in used:
            if library.lower() not in libraries:
                libraries.append(library.lower())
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
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    parser.add_argument("--samples", type=int, default=0, help="Limit inputs; 0 replays the full recording")
    parser.add_argument("--vectors-only", action="store_true")
    parser.add_argument("--vivado", default=os.environ.get("VIVADO", "vivado"))
    args = parser.parse_args()
    build = Path(os.environ.get("IMU_BUILD_DIR", ROOT / ".build")).resolve()
    out = build / "simulation"
    out.mkdir(parents=True, exist_ok=True)
    project = args.project.resolve()
    vectors(args.dataset, args.calibration, out, args.samples)
    if not args.vectors_only:
        simulate(out, args.vivado, project)


if __name__ == "__main__":
    main()
