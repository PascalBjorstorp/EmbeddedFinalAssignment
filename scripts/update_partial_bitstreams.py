#!/usr/bin/env python3
"""Refresh the embedded DFX images from a single implemented Vivado project.

No flash, synthesis or firmware build is performed. Run after all three
implementations have passed timing and PR Verify. Regenerate the Vitis
platform rather than using this script if the static PS interface changed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
import zipfile

ROOT = Path(__file__).resolve().parents[1]
RUNS = (("geo","impl_1","GeoCNN_inst_0"),("direct","impl_direct","CNN_NN_inst_0"),("snn","impl_snn","SNN_NN_inst_0"))

def sha(data):
    return hashlib.sha256(data).hexdigest()

def payload(bit):
    # Parse the tagged .bit container, not a search for a sync word.
    pos=2+int.from_bytes(bit[:2],"big")
    if bit[pos:pos+2]!=b"\x00\x01": raise ValueError("Invalid bit header")
    pos+=2
    for tag in b"abcd":
        if bit[pos]!=tag: raise ValueError("Invalid bit header tag")
        pos+=1
        size=int.from_bytes(bit[pos:pos+2],"big"); pos+=2+size
    if bit[pos]!=ord("e"): raise ValueError("No configuration payload")
    size=int.from_bytes(bit[pos+1:pos+5],"big"); data=bit[pos+5:]
    if len(data)!=size or size%4 or bytes.fromhex("aa995566") not in data[:1024]:
        raise ValueError("Invalid configuration payload length or sync word")
    return data

def write_header(path, partials):
    with path.open("w") as f:
        f.write("#ifndef DFX_BITSTREAMS_H\n#define DFX_BITSTREAMS_H\n#include <stdint.h>\n")
        for name,data in partials.items():
            f.write(f"static const uint32_t {name}[] __attribute__((aligned(64))) = {{\n")
            for i in range(0,len(data),32):
                f.write("    "+",".join(f"0x{v:08x}U" for (v,) in struct.iter_unpack(">I",data[i:i+32]))+",\n")
            f.write("};\n")
        f.write("static const struct { const uint32_t *data; uint32_t size; } dfx_bitstreams[] = {\n"
                +", ".join("{"+name+",sizeof "+name+"}" for name in partials)+"\n};\n#endif\n")

def load_implemented(hardware):
    runs=hardware/"VivadoIntegration.runs"
    full=runs/"impl_1/GestureIntegration_wrapper.bit"
    full_data=full.read_bytes()
    # Do not silently use older geo.bin/direct.bin/snn.bin left by a batch export.
    partials={}
    for name,run,module in RUNS:
        files=list((runs/run).glob(f"GestureIntegration_i_NeuralNetwork_0_{module}_partial.bit"))
        if len(files)!=1: raise RuntimeError(f"Expected one implemented {name} partial: {files}")
        partials[name]=payload(files[0].read_bytes())
    # Export an XSA from the parent run before refreshing the firmware.
    matching=[]
    for xsa in (hardware/"GestureIntegration.xsa",hardware/"GestureIntegration_wrapper.xsa"):
        if not xsa.is_file(): continue
        with zipfile.ZipFile(xsa) as z:
            bits=[n for n in z.namelist() if n.endswith(".bit")]
            if len(bits)==1 and payload(z.read(bits[0]))==payload(full_data):
                matching.append(xsa)
    if not matching: raise RuntimeError("Export a fresh XSA including the matching full bitstream from Vivado first")
    return full,matching[0],partials

def refresh(hardware,workspace):
    full,xsa,partials=load_implemented(hardware)
    app=workspace/"GestureCapture"
    header=app/"src/dfx_bitstreams.h"
    bit=app/"_ide/bitstream/GestureIntegration.bit"
    if not header.is_file() or not bit.parent.is_dir():
        raise RuntimeError("Existing GestureCapture application required")
    # Write only after validating all input files.
    write_header(header,partials)
    shutil.copy2(full,bit)
    manifest={"full_sha256":sha(full.read_bytes()),"xsa_sha256":sha(xsa.read_bytes()),
              "partials":{name:{"bytes":len(data),"sha256":sha(data)} for name,data in partials.items()}}
    (app/"dfx_images.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps(manifest,indent=2))
    print("Rebuild GestureCapture.elf and program the matching full image; no board changes made.")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hardware",type=Path,default=ROOT/"Vivado/GestureIntegration")
    p.add_argument("--workspace",type=Path,default=ROOT/"VitisFiles/GestureIntegration")
    a=p.parse_args()
    refresh(a.hardware.resolve(),a.workspace.resolve())
