#!/usr/bin/env python3
"""Extract report metrics from completed Vivado and Vitis HLS projects."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil

ROOT=Path(__file__).resolve().parents[1]
CORES={"Geometry features":("geometry_features","geometry_features"),
       "GeoCNN":("geometry_cnn","geometry_cnn"),
       "Direct CNN":("CNN_direct","direct_cnn"),
       "SNN":("SNN","SNNClassify")}
RUNS={"GeoCNN":"impl_1","Direct CNN":"impl_direct","SNN":"impl_snn"}

def parse_hls(path):
    s=path.read_text()
    target,period,uncertainty=map(float,re.search(r"ap_clk\s*\|\s*([\d.]+) ns\|\s*([\d.]+) ns\|\s*([\d.]+) ns",s).groups())
    latency=re.search(r"\|\s*(\d+)\|\s*(\d+)\|\s*[\d.]+ (?:ns|us|ms|s)\|",s)
    lo,hi=map(int,latency.groups())
    bram,dsp,ff,lut=map(int,re.search(r"^\|Total\s*\|\s*(\d+)\|\s*(\d+)\|\s*(\d+)\|\s*(\d+)\|",s,re.M).groups())
    return dict(clock_ns=target,uncertainty_ns=uncertainty,estimated_period_ns=period,
                estimated_slack_ns=round(target-uncertainty-period,3),min_cycles=lo,max_cycles=hi,
                max_latency_us=hi*target/1000,dsp=dsp,bram18k=bram,lut=lut,ff=ff)

def collect(hardware,hls,output):
    output.mkdir(parents=True,exist_ok=True)
    data={"toolchain":"Vivado/Vitis HLS 2025.2","device":"xc7z020clg400-1",
          "hls":{},"implementation":{},"notes":"HLS estimates per core; Vivado utilization is whole-design placed utilization, not RM-only or routed power. Timing is post-route physical optimization."}
    for name,(folder,top) in CORES.items():
        path=hls/folder/folder/"hls/syn/report"/f"{top}_csynth.rpt"
        if not path.is_file():
            core=top if folder=="CNN_direct" else folder
            path=hls/core/core/"solution1/syn/report"/f"{top}_csynth.rpt"
        data["hls"][name]=parse_hls(path)
        # Keep the original core summary report, not any generated RTL.
        shutil.copyfile(path,output/f"{top}_csynth.rpt")
    for name,run in RUNS.items():
        folder=hardware/"VivadoIntegration.runs"/run
        report=folder/"GestureIntegration_wrapper_timing_summary_postroute_physopted.rpt"
        s=report.read_text()
        timing=re.search(r"WNS\(ns\).*?\n\s*-+.*?\n\s*([-\d.]+)\s+([-\d.]+)\s+(\d+)\s+(\d+)\s+([-\d.]+)\s+([-\d.]+)\s+(\d+)",s,re.S)
        wns,tns,fail,_,whs,ths,hfail=timing.groups()
        util=folder/"GestureIntegration_wrapper_utilization_placed.rpt"
        u=util.read_text()
        def metric(label):
            return float(re.search(r"^\| "+re.escape(label)+r"\s*\|\s*([\d.]+)\s*\|",u,re.M)[1])
        entry=dict(wns_ns=float(wns),tns_ns=float(tns),setup_failing_endpoints=int(fail),
                   whs_ns=float(whs),ths_ns=float(ths),hold_failing_endpoints=int(hfail),
                   placed_lut=int(metric("Slice LUTs")),placed_ff=int(metric("Slice Registers")),
                   placed_bram36_equivalent=metric("Block RAM Tile"),placed_dsp=int(metric("DSPs")))
        # Archive summary excerpt rather than multi-megabyte lists of routed paths.
        start=s.index("WNS(ns)"); end=s.find("Intra Clock Table",start)
        (output/f"{run}_timing_excerpt.txt").write_text(s[:s.find("Table of Contents")]+s[start:end if end>start else start+2500])
        shutil.copyfile(util,output/f"{run}_utilization.rpt")
        if run!="impl_1":
            verification=[line for line in (folder/"runme.log").read_text().splitlines() if "PR_VERIFY:" in line and "are compatible" in line]
            entry["pr_verify_passed"]=bool(verification)
            (output/f"{run}_pr_verify.txt").write_text("\n".join(verification)+"\n")
        data["implementation"][name]=entry
    full=hardware/"VivadoIntegration.runs/impl_1/GestureIntegration_wrapper.bit"
    data["full_bitstream_sha256"]=hashlib.sha256(full.read_bytes()).hexdigest()
    (output/"summary.json").write_text(json.dumps(data,indent=2)+"\n")
    print(json.dumps(data,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hardware",type=Path,default=ROOT/"Vivado/GestureIntegration")
    p.add_argument("--hls",type=Path,default=ROOT/"VitisFiles/hls")
    p.add_argument("--output",type=Path,default=ROOT/"AnalysisResults/hardware")
    a=p.parse_args();collect(a.hardware,a.hls,a.output)
