"""Create and build the standalone Zynq platform and application with Vitis."""
import os
from pathlib import Path
import shutil
import vitis

root = Path(__file__).resolve().parents[1]
out = Path(os.environ["IMU_BUILD_DIR"])
workspace = out / "vitis"
xsa = Path(os.environ["IMU_XSA"])
domain = "standalone_ps7_cortexa9_0"
if workspace.exists() or not xsa.is_file():
    raise RuntimeError(f"Workspace already exists or XSA missing: {workspace}, {xsa}")

client = vitis.create_client()
try:
    client.set_workspace(str(workspace))
    platform = client.create_platform_component(
        name="DataFetcher", hw_design=str(xsa), os="standalone",
        cpu="ps7_cortexa9_0", domain_name=domain,
    )
    platform.build()
    xpfm = workspace / "DataFetcher/export/DataFetcher/DataFetcher.xpfm"
    if not xpfm.is_file():
        raise RuntimeError("Platform build did not generate the XPFM")
    app = client.create_app_component(
        name="DataTransmitter", platform=str(xpfm), domain=domain,
        template="hello_world",
    )
    # The template supplies platform.c, platform.h and the linker script.
    # Replace the template main and copy the tracked application sources.
    source = root / "VitisFiles/application"
    for pattern in ("*.c", "*.h"):
        for path in source.glob(pattern):
            shutil.copy2(path, workspace / "DataTransmitter/src" / path.name)
    app.build()
    elf = workspace / "DataTransmitter/build/DataTransmitter.elf"
    if not elf.is_file():
        raise RuntimeError("Application build did not generate the ELF")
    print(f"Vitis workspace: {workspace}\nApplication: {elf}")
finally:
    vitis.dispose()
