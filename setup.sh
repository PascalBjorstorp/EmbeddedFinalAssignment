#!/usr/bin/env bash
# Reconstruct the project without overwriting existing Vivado/Vitis workspaces.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mode="${1:-all}"
case "$mode" in
    all|quick|vivado|hardware|software) ;;
    -h|--help)
        echo "Usage: ./setup.sh [all|quick|vivado|hardware|software]"
        echo "  all       Rebuild FPGA hardware and Vitis application (default)"
        echo "  quick     Recreate Vivado project and build software using checked-in XSA"
        echo "  vivado    Recreate Vivado project only"
        echo "  hardware  Recreate Vivado project, build bitstream and export XSA"
        echo "  software  Build platform/application from generated or checked-in XSA"
        echo "Set IMU_BUILD_DIR for a separate output directory (default: .build)."
        exit 0 ;;
    *) echo "Unknown mode: $mode" >&2; exit 2 ;;
esac
export IMU_BUILD_DIR="$(realpath -m "${IMU_BUILD_DIR:-$root/.build}")"
export IMU_JOBS="${IMU_JOBS:-8}"
if [[ -n "${IMU_XSA:-}" ]]; then export IMU_XSA="$(realpath -m "$IMU_XSA")"; fi
vivado="${VIVADO:-vivado}"
vitis="${VITIS:-vitis}"
if [[ "$mode" != software ]]; then
    command -v "$vivado" >/dev/null || { echo "Vivado 2025.2 is not on PATH" >&2; exit 1; }
    [[ ! -e "$IMU_BUILD_DIR/vivado" ]] || { echo "Vivado project already exists; choose a new IMU_BUILD_DIR" >&2; exit 1; }
fi
if [[ "$mode" != vivado && "$mode" != hardware ]]; then
    command -v "$vitis" >/dev/null || { echo "Vitis 2025.2 is not on PATH" >&2; exit 1; }
    [[ ! -e "$IMU_BUILD_DIR/vitis" ]] || { echo "Vitis workspace already exists; choose a new IMU_BUILD_DIR" >&2; exit 1; }
fi
mkdir -p "$IMU_BUILD_DIR"
cd "$IMU_BUILD_DIR"
if [[ "$mode" != software ]]; then
    build=0
    [[ "$mode" == all || "$mode" == hardware ]] && build=1
    "$vivado" -mode batch -source "$root/scripts/setup_vivado.tcl" \
        -tclargs "$IMU_BUILD_DIR" "$build" 2>&1 | tee vivado_setup.log
    [[ -f vivado/IMU.xpr && -f vivado/IMU.srcs/sources_1/bd/IMU_data_transmitter/IMU_data_transmitter.bd ]] || {
        echo "Missing Vivado project or top-level block design" >&2; exit 1;
    }
    if [[ "$build" == 1 ]]; then
        [[ -s IMU_data_transmitter_wrapper.xsa ]] || { echo "Missing rebuilt XSA" >&2; exit 1; }
    fi
fi
if [[ "$mode" != vivado && "$mode" != hardware ]]; then
    generated="$IMU_BUILD_DIR/IMU_data_transmitter_wrapper.xsa"
    bundled="$root/VivadoFiles/IMU_data_transmitter_wrapper.xsa"
    case "$mode" in
        all) export IMU_XSA="$generated" ;;
        quick) export IMU_XSA="$bundled" ;;
        software)
            export IMU_XSA="${IMU_XSA:-$generated}"
            if [[ "$IMU_XSA" == "$generated" && ! -f "$generated" ]]; then
                export IMU_XSA="$bundled"
            fi ;;
    esac
    [[ -f "$IMU_XSA" ]] || { echo "XSA not found: $IMU_XSA" >&2; exit 1; }
    echo "Vitis hardware input: $IMU_XSA"
    # Some Linux installations need the OpenSSL libraries shipped with AMD CMake.
    amd_root="$(dirname "$(dirname "$(dirname "$(realpath "$(command -v "$vitis")")")")")"
    for libs in "$amd_root"/tps/lnx64/cmake-*/libs/Ubuntu; do
        if [[ -d "$libs" ]]; then
            export LD_LIBRARY_PATH="$libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
            break
        fi
    done
    "$vitis" -s "$root/scripts/setup_vitis.py" 2>&1 | tee vitis_setup.log
    [[ -f vitis/DataTransmitter/build/DataTransmitter.elf ]] || { echo "Missing application ELF" >&2; exit 1; }
fi
echo "Setup complete: $IMU_BUILD_DIR"
