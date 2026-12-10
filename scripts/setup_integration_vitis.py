"""Build the integration PS application from the matching integration XSA."""
from pathlib import Path
import os
import shutil
import sys
import vitis

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here))
from update_partial_bitstreams import load_implemented, write_header
out = Path(os.environ.get("INTEGRATION_BUILD_DIR", here.parent/"Vivado/GestureIntegration")).resolve()
workspace = Path(os.environ.get("INTEGRATION_VITIS_DIR", here.parent/"VitisFiles/GestureIntegration")).resolve()
xsa = out/"GestureIntegration.xsa"
domain = "standalone_ps7_cortexa9_0"
if workspace.exists() or not xsa.is_file():
    raise RuntimeError(f"Existing workspace or missing generated hardware: {workspace}, {out}")
full, xsa, partials = load_implemented(out)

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
    write_header(src/"dfx_bitstreams.h",partials)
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

