#!/usr/bin/env python3
"""Evaluate the three deployed fixed-point HLS implementations on the same recorded test windows."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HLS = ROOT / "VitisFiles/hls"
sys.path.insert(0, str(ROOT))
from SNN.evaluate_test import vitis_include

MODES = ("unfiltered", "FIR", "IIR")
CLASSES = ("idle", "square", "triangle", "circle", "stroke")
CORES = {
    "GeoCNN": ("geometry_features/geometry_features.cpp", "geometry_cnn/geometry_cnn.cpp"),
    "Direct CNN": ("CNN_direct/direct_cnn.cpp",),
    "SNN": ("SNN/SNN.cpp",),
}
HEADERS = {
    "GeoCNN": ("geometry_features/geometry_features_constants.h", "geometry_cnn/geometry_cnn_constants.h"),
    "Direct CNN": ("CNN_direct/model/direct_cnn_constants.h",),
    "SNN": ("SNN/direct_weights.h", "SNN/snn.h"),
}
DRIVER = r"""
#include <cstdint>
#include <fstream>
#include <ap_int.h>
#include <hls_stream.h>
void direct_cnn(hls::stream<ap_uint<96>>& samples, ap_uint<3>& predicted);
void geometry_features(hls::stream<ap_uint<96>>& samples, hls::stream<ap_uint<27>>& features);
void geometry_cnn(hls::stream<ap_uint<27>>& features, ap_uint<3>& predicted);
void SNNClassify(hls::stream<ap_uint<96>>& samples, ap_uint<3>& predicted);
int main(int argc, char **argv) {
    if (argc != 3) return 1;
    std::ifstream input(argv[1], std::ios::binary);
    std::ofstream output(argv[2], std::ios::binary);
    if (!input || !output) return 1;
    int16_t window[147][6];
    while (input.read(reinterpret_cast<char*>(window), sizeof window)) {
        hls::stream<ap_uint<96>> samples;
        for (const auto& row : window) {
            ap_uint<96> word=0;
            for (int axis=0;axis<6;++axis) {
                const int lane=(axis+3)%6;
                word.range(16*lane+15,16*lane)=static_cast<uint16_t>(row[axis]);
            }
            samples.write(word);
        }
        ap_uint<3> prediction=7;
#if NETWORK == 0
        hls::stream<ap_uint<27>> features;
        geometry_features(samples,features);
        if (!samples.empty() || features.size()!=66) return 2;
        geometry_cnn(features,prediction);
        if (!features.empty()) return 2;
#elif NETWORK == 1
        direct_cnn(samples,prediction);
#else
        SNNClassify(samples,prediction);
#endif
        if (!samples.empty() || prediction>=5) return 2;
        uint8_t c=prediction.to_uint();
        output.write(reinterpret_cast<const char*>(&c),1);
    }
    return input.eof() && input.gcount()==0 && output ? 0 : 1;
}
"""
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def evaluate(dataset, include, output):
    with np.load(dataset, allow_pickle=False) as d:
        assert tuple(d["classes"]) == CLASSES
        assert tuple(d["channels"]) == ("ax","ay","az","gx","gy","gz")
        assert np.all(d["splits"] == "test") and not np.any(d["training_only"])
        ids, labels = d["recording_ids"], d["labels"]
        assert len(set(ids)) == len(ids)
        views = {q: np.stack([d[f"{m}_{q}"] for m in MODES],axis=1).astype("<i2")
                 for q in ("q6","q12")}
    output.mkdir(parents=True, exist_ok=True)
    rows, summary = [], {"dataset_sha256":digest(dataset),"recordings":len(labels),
        "classes":CLASSES,"modes":MODES,"method":"C++ fixed-point HLS top functions; one aligned window per recording and filter; no RTL or board timing claims",
        "networks":{}}
    with tempfile.TemporaryDirectory(prefix="gesture-eval-") as tmp:
        tmp=Path(tmp); driver=tmp/"infer.cpp"; driver.write_text(DRIVER)
        for q, x in views.items():
            assert x.shape==(len(labels),3,147,6)
            x.tofile(tmp/f"{q}.bin")
        for idx,(name,files) in enumerate(CORES.items()):
            exe=tmp/"infer"; predictions=tmp/"predictions.bin"
            cmd=["g++","-std=c++14","-O3","-Wno-unknown-pragmas",f"-DNETWORK={idx}",
                "-I",str(include),"-I",str(HLS/"CNN_direct/model"),*map(str,(HLS/f for f in files)),str(driver),"-o",str(exe)]
            subprocess.run(cmd,check=True)
            subprocess.run([str(exe),str(tmp/("q6.bin" if idx==0 else "q12.bin")),str(predictions)],check=True)
            p=np.fromfile(predictions,dtype=np.uint8).reshape(len(labels),3)
            assert np.all(p<5)
            entry={"source_sha256":{f:digest(HLS/f) for f in (*files,*HEADERS[name])},"by_mode":{}}
            for j,mode in enumerate(MODES):
                cm=np.zeros((5,5),dtype=int)
                np.add.at(cm,(labels,p[:,j]),1)
                f1=np.divide(2*cm.diagonal(),cm.sum(0)+cm.sum(1),out=np.zeros(5),where=(cm.sum(0)+cm.sum(1))!=0)
                entry["by_mode"][mode]={"correct":int(cm.trace()),"accuracy":float(cm.trace()/len(labels)),
                    "macro_f1":float(f1.mean()),"confusion_matrix":cm.tolist()}
                rows.extend((name,mode,str(i),CLASSES[int(y)],CLASSES[int(a)]) for i,y,a in zip(ids,labels,p[:,j]))
                print(name,mode,int(cm.trace()),"/",len(labels),flush=True)
            summary["networks"][name]=entry
    with (output/"predictions.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n"); w.writerow(("network","mode","recording_id","expected","prediction"));w.writerows(rows)
    (output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,default=ROOT/"TestData/processed/dataset.npz")
    p.add_argument("--vitis-include",type=Path,default=vitis_include())
    p.add_argument("--output",type=Path,default=ROOT/"AnalysisResults/classification")
    args=p.parse_args()
    if not args.vitis_include or not (args.vitis_include/"ap_int.h").is_file():p.error("Set --vitis-include to the Vitis HLS include directory")
    evaluate(args.dataset,args.vitis_include,args.output)
