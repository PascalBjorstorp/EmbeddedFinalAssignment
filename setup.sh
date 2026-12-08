#!/usr/bin/env bash
# Reconstruct the project without overwriting existing Vivado/Vitis workspaces.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mode="${1:-all}"
case "$mode" in
    all|quick|vivado|hardware|software|check) ;;
    -h|--help)
        echo "Usage: ./setup.sh [all|quick|vivado|hardware|software|check]"
        echo "  all       Rebuild FPGA hardware and Vitis application (default)"
        echo "  quick     Alias for all (build matching hardware and software)"
        echo "  vivado    Recreate Vivado project only"
        echo "  hardware  Recreate Vivado project, build bitstream and export XSA"
        echo "  software  Build platform/application from generated or explicitly selected XSA"
        echo "  check     Detect installed tools without building anything"
        echo "Set IMU_BUILD_DIR for a separate output directory (default: .build)."
        exit 0 ;;
    *) echo "Unknown mode: $mode" >&2; exit 2 ;;
esac
export IMU_BUILD_DIR="$(realpath -m "${IMU_BUILD_DIR:-$root/.build}")"
export IMU_JOBS="${IMU_JOBS:-2}"
if [[ -n "${IMU_XSA:-}" ]]; then export IMU_XSA="$(realpath -m "$IMU_XSA")"; fi
# Detect a matching installation, including the two common AMD directory layouts.
# Prefer explicit paths, then PATH, then standard and home installation folders.
vivado="${VIVADO:-$(command -v vivado || true)}"
vitis="${VITIS:-$(command -v vitis || true)}"
if [[ -z "$vivado" || -z "$vitis" ]]; then
    for release in 2026.1 2025.2; do
        for base in /tools/Xilinx /tools/AMD /opt/Xilinx /opt/AMD /opt/amd /opt "$HOME"/Xilinx "$HOME"/AMD "$HOME" "$HOME"/* "$HOME"/*/*; do
            for layout in "$base/$release" "$base"; do
                if [[ -x "$layout/Vivado/bin/vivado" && -x "$layout/Vitis/bin/vitis" ]]; then
                    vivado="$layout/Vivado/bin/vivado"
                    vitis="$layout/Vitis/bin/vitis"
                    break 3
                elif [[ -x "$layout/Vivado/$release/bin/vivado" && -x "$layout/Vitis/$release/bin/vitis" ]]; then
                    vivado="$layout/Vivado/$release/bin/vivado"
                    vitis="$layout/Vitis/$release/bin/vitis"
                    break 3
                fi
            done
        done
    done
fi
# Explicit overrides remain available for unusual installation locations.
vivado="${VIVADO:-$vivado}"
vitis="${VITIS:-$vitis}"
if [[ -z "$vivado" || -z "$vitis" ]]; then
    echo "Could not locate Vivado and Vitis. Install both (2025.2 or 2026.1), or set VIVADO and VITIS to their executable paths." >&2
    exit 1
fi
vivado="$(command -v "$vivado")"
vitis="$(command -v "$vitis")"
vivado_release="$("$vivado" -version | sed -nE 's/.*[Vv]ivado v([0-9]+\.[0-9]+).*/\1/p' | head -1)"
vitis_release="$("$vitis" -v | sed -nE 's/.*Vitis v([0-9]+\.[0-9]+).*/\1/p' | head -1)"
if [[ "$vivado_release" != "$vitis_release" || ! "$vivado_release" =~ ^(2025\.2|2026\.1)$ ]]; then
    echo "Use a matching Vivado/Vitis 2025.2 or 2026.1 pair (found $vivado_release / $vitis_release)." >&2
    exit 1
fi
echo "Vivado $vivado_release: $vivado"
echo "Vitis  $vitis_release: $vitis"
if [[ "$vivado_release" == 2026.1 ]]; then
    echo "2026.1 support is experimental; rebuilding hardware with the local toolchain."
    if [[ "$mode" == quick ]]; then mode=all; fi
fi
if [[ "$mode" == check ]]; then exit 0; fi
if [[ "$mode" == quick ]]; then mode=all; fi
if [[ "$mode" != software ]]; then
    command -v "$vivado" >/dev/null || { echo "Vivado 2025.2 is not on PATH" >&2; exit 1; }
    [[ ! -e "$root/Vivado/IMU_data_transmitter/Vivado.xpr" ]] || { echo "Close Vivado and move the existing Vivado/IMU_data_transmitter/ folder to a backup before rebuilding." >&2; exit 1; }
fi
if [[ "$mode" != vivado && "$mode" != hardware ]]; then
    command -v "$vitis" >/dev/null || { echo "Vitis 2025.2 is not on PATH" >&2; exit 1; }
    [[ ! -e "$IMU_BUILD_DIR/vitis" ]] || { echo "Vitis workspace already exists; choose a new IMU_BUILD_DIR" >&2; exit 1; }
fi
mkdir -p "$IMU_BUILD_DIR"
cd "$IMU_BUILD_DIR"
if [[ "$mode" != software ]]; then
    hls="${VITIS_RUN:-$(dirname "$vitis")/vitis-run}"
    [[ -x "$hls" ]] || { echo "Set VITIS_RUN to the matching vitis-run executable." >&2; exit 1; }
    for core in imu_compensate FIR_lowpass IIR_lowpass; do
        IMU_HLS_CORE="$core" "$hls" --mode hls --tcl "$root/scripts/setup_hls.tcl" 2>&1 | tee "$core.log"
        [[ -s "$IMU_BUILD_DIR/ip/$core/component.xml" ]] || exit 1
    done
    build=0
    [[ "$mode" == all || "$mode" == hardware ]] && build=1
    "$vivado" -mode batch -source "$root/scripts/setup_vivado.tcl" \
        -tclargs "$IMU_BUILD_DIR" "$build" 2>&1 | tee vivado_setup.log
    [[ -f "$root/Vivado/IMU_data_transmitter/Vivado.xpr" && -f "$root/Vivado/IMU_data_transmitter/Vivado.srcs/sources_1/bd/IMU_data_transmitter/IMU_data_transmitter.bd" ]] || {
        echo "Missing Vivado project or top-level block design" >&2; exit 1;
    }
    if [[ "$build" == 1 ]]; then
        [[ -s IMU_data_transmitter_wrapper.xsa ]] || { echo "Missing rebuilt XSA" >&2; exit 1; }
    fi
fi
if [[ "$mode" != vivado && "$mode" != hardware ]]; then
    generated="$IMU_BUILD_DIR/IMU_data_transmitter_wrapper.xsa"
    case "$mode" in
        all) export IMU_XSA="$generated" ;;
        software) export IMU_XSA="${IMU_XSA:-$generated}" ;;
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
