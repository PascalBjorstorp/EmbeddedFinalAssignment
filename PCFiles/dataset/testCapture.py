"""Replay the actual exported HLS RTL and generated integration BRAM in XSim."""
from pathlib import Path
import argparse
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
from testDataHandler import DEFAULT_CAL, DEFAULT_DATA, vectors
from xml.etree import ElementTree


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vivado", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "Vivado/GestureIntegration")
    parser.add_argument("--samples", type=int, default=848)
    args = parser.parse_args()
    out = args.out.resolve()
    run = out / "test_pipeline"
    run.mkdir(parents=True, exist_ok=True)
    project = out / "VivadoIntegration.xpr"
    vectors(DEFAULT_DATA, DEFAULT_CAL, run, args.samples, project).replace(run/"capture_vectors.txt")
    bd = out / "VivadoIntegration.gen/sources_1/bd/GestureIntegration/bd"
    ip = bd / "DataHandler_parallel_inst_0/ip"
    bram_ip = bd / "bramHandling_gesture_inst_0/ip"
    vhdl = [ROOT / "VivadoFiles/DataHandler/imu_sample_cdc.vhd", ROOT / "VivadoFiles/DataHandler/filter_sync.vhd",
            ROOT / "VivadoFiles/DataHandler/Decimation.vhd", ROOT / "VivadoFiles/bramHandling/bram_writer.vhd"]
    vhdl += sorted(ip.glob("*/hdl/ip/*/sim/*.vhd"))
    for name in ("FIR", "IIR"):
        vhdl += sorted(ip.glob(f"DataHandler_parallel_inst_0_{name}_0/sim/*.vhd"))
    vhdl += [ROOT / "VivadoFiles/sim/tb_capture_pipeline.vhd"]
    repos = [Path(opt.attrib["Val"].replace("$PPRDIR", str(out)))
             for opt in ElementTree.parse(project).iter("Option") if opt.get("Name") == "IPRepoPath"]
    cores = [repo/core for repo in repos for core in ("imu_compensate", "FIR_lowpass", "IIR_lowpass")
             if (repo/core/"component.xml").is_file()]
    if len(cores) != 3:
        raise ValueError(f"Expected three acquisition IP cores in {project}")
    verilog = sorted(p for core in cores for p in (core/"hdl/verilog").glob("*.v"))
    verilog += sorted(bram_ip.glob("bramHandling_gesture_inst_0_ring_mem_0/sim/*.v"))
    bin_dir = args.vivado.resolve().parent
    verilog += [bin_dir.parent/"data/verilog/src/glbl.v"]
    for p in (p for core in cores for p in (core/"hdl/verilog").glob("*.dat")):
        shutil.copyfile(p, run/p.name)
    def call(tool, *params):
        log = run / (tool+".log")
        with log.open("w") as f:
            p = subprocess.run([str(bin_dir/tool), *map(str,params)], cwd=run,
                               stdout=f, stderr=subprocess.STDOUT)
        if p.returncode:
            raise RuntimeError(log.read_text()[-5000:])
        if tool == "xsim":
            text = log.read_text()
            if "PASS: real input" not in text or "Failure:" in text:
                raise RuntimeError(text[-5000:])
            print(next(line for line in text.splitlines() if "PASS:" in line))
    call("xvhdl", "-2008", *vhdl)
    call("xvlog", *verilog)
    call("xelab", "-debug", "off", "-mt", "2", "-L", "xpm", "-L", "unisims_ver",
         "-L", "unisim", "-L", "unimacro_ver", "-L", "secureip", "-L", "blk_mem_gen_v8_4_12",
         "-L", "floating_point_v7_1_21", "work.tb_capture_pipeline", "work.glbl", "-s", "capture_pipeline")
    call("xsim", "capture_pipeline", "-runall")


if __name__ == "__main__":
    main()

