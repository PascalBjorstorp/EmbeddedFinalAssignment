"""Build the integration PS application from the matching integration XSA."""
from pathlib import Path
import os
import shutil
import struct
import vitis

here = Path(__file__).resolve().parent
out = Path(os.environ.get("INTEGRATION_BUILD_DIR", here.parent/"Vivado/GestureIntegration")).resolve()
workspace = here.parent/"VitisFiles/GestureIntegration"
xsa = out/"GestureIntegration.xsa"
domain = "standalone_ps7_cortexa9_0"
if workspace.exists() or not xsa.is_file():
    raise RuntimeError(f"Existing workspace or missing XSA: {workspace}, {xsa}")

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
    # Provision all three genuine partial bitstreams together, never fake RMs.
    # The Vivado .bin is big-endian; uint32_t constants place its words in
    # little-endian DDR, as in Assignment 2.
    partial_dir = os.environ.get("GESTURE_PARTIAL_DIR")
    if partial_dir:
        with (src/"dfx_bitstreams.h").open("w") as f:
            f.write("#ifndef DFX_BITSTREAMS_H\n#define DFX_BITSTREAMS_H\n#include <stdint.h>\n")
            names = ("geo",) if os.environ.get("GESTURE_GEO_TEST")=="1" else ("geo", "direct", "snn")
            for name in names:
                data = (Path(partial_dir)/f"{name}.bin").read_bytes()
                if len(data)%4 or bytes.fromhex("aa995566") not in data[:1024]:
                    raise ValueError(f"{name}.bin is not a big-endian configuration binary")
                f.write(f"static const uint32_t {name}[] __attribute__((aligned(64))) = {{\n")
                for i in range(0,len(data),32):
                    words=struct.iter_unpack(">I",data[i:i+32])
                    f.write("    "+",".join(f"0x{w:08x}U" for (w,) in words)+",\n")
                f.write("};\n")
            f.write("static const struct { const uint32_t *data; uint32_t size; } dfx_bitstreams[] = {\n"
                    + ", ".join("{"+name+",sizeof "+name+"}" for name in names)+"\n};\n#endif\n")
        # A generated source-level define avoids changing template build flags.
        main = src/"helloworld.c"
        main.write_text("#define GESTURE_DFX_BITSTREAMS 1\n"+main.read_text())
    app.build()
    elf = workspace/"GestureCapture/build/GestureCapture.elf"
    if not elf.is_file():
        raise RuntimeError("Application build did not generate ELF")
    print(f"Application: {elf}")
finally:
    vitis.dispose()

