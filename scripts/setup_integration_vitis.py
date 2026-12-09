"""Build the integration PS application from the matching integration XSA."""
from pathlib import Path
import os
import shutil
import struct
import json
import vitis

here = Path(__file__).resolve().parent
out = Path(os.environ.get("INTEGRATION_BUILD_DIR", here.parent/"Vivado/GestureIntegration_v2")).resolve()
workspace = Path(os.environ.get("INTEGRATION_VITIS_DIR", here.parent/"VitisFiles/GestureIntegration")).resolve()
xsa = out/"GestureIntegration.xsa"
domain = "standalone_ps7_cortexa9_0"
bd = out/"VivadoIntegration.srcs/sources_1/bd/Inference/Inference.bd"
if workspace.exists() or not xsa.is_file() or not bd.is_file():
    raise RuntimeError(f"Existing workspace or missing generated hardware: {workspace}, {out}")
parameters = json.loads(bd.read_text())["design"]["components"]["Scheduler"].get("parameters", {})
geo_only = str(parameters.get("GEO_TEST", {}).get("value", "false")).lower() in ("true", "1")
names = ("geo",) if geo_only else ("geo", "direct", "snn")
partials = {}
for name in names:
    data = (out/f"{name}.bin").read_bytes()
    if not data or len(data)%4 or bytes.fromhex("aa995566") not in data[:1024]:
        raise ValueError(f"{name}.bin is not a big-endian configuration binary")
    partials[name] = data

workspace.parent.mkdir(parents=True, exist_ok=True)
os.chdir(workspace.parent)
client = vitis.create_client()
try:
    client.set_workspace(str(workspace))
    platform = client.create_platform_component(name="GesturePlatform", hw_design=str(xsa),
        os="standalone", cpu="ps7_cortexa9_0", domain_name=domain)
    platform.build()
    xpfm = workspace/"GesturePlatform/export/GesturePlatform/GesturePlatform.xpfm"
    if not xpfm.is_file():
        raise RuntimeError("Platform build did not generate XPFM")
    app = client.create_app_component(name="GestureCapture", platform=str(xpfm),
        domain=domain, template="hello_world")
    src = workspace/"GestureCapture/src"
    shutil.copy2(here.parent/"VitisFiles/application/GestureCapture/main.c", src/"helloworld.c")
    shutil.copy2(here.parent/"VitisFiles/application/GestureCapture/capture_reader.h", src/"capture_reader.h")
    shutil.copy2(here.parent/"VitisFiles/application/imu_stream.h", src/"imu_stream.h")
    # Big-endian configuration words are stored as little-endian uint32_t in DDR.
    with (src/"dfx_bitstreams.h").open("w") as f:
        f.write("#ifndef DFX_BITSTREAMS_H\n#define DFX_BITSTREAMS_H\n#include <stdint.h>\n")
        for name, data in partials.items():
            f.write(f"static const uint32_t {name}[] __attribute__((aligned(64))) = {{\n")
            for i in range(0,len(data),32):
                words = struct.iter_unpack(">I",data[i:i+32])
                f.write("    "+",".join(f"0x{w:08x}U" for (w,) in words)+",\n")
            f.write("};\n")
        f.write("static const struct { const uint32_t *data; uint32_t size; } dfx_bitstreams[] = {\n"
                + ", ".join("{"+name+",sizeof "+name+"}" for name in names)+"\n};\n#endif\n")
    # Use the generated application configuration, not debug-level -O0.
    config = src/"UserConfig.cmake"
    text = config.read_text()
    old = "set(USER_COMPILE_OPTIMIZATION_LEVEL -O0)"
    if old not in text:
        raise RuntimeError("Unexpected Vitis application optimization setting")
    config.write_text(text.replace(old, "set(USER_COMPILE_OPTIMIZATION_LEVEL -O2)"))
    app.build()
    elf = workspace/"GestureCapture/build/GestureCapture.elf"
    if not elf.is_file():
        raise RuntimeError("Application build did not generate ELF")
    print(f"Application: {elf}")
finally:
    vitis.dispose()

