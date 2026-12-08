param(
    [Parameter(Position = 0)]
    [string]$Mode = "all",
    [switch]$Help
)

$ErrorActionPreference = "Stop"

function Show-Usage {
    @"
Usage: .\setup.ps1 [all|quick|vivado|hardware|software|check]
  all       Rebuild FPGA hardware and Vitis application (default)
  quick     Alias for all (build matching hardware and software)
  vivado    Recreate Vivado project only
  hardware  Recreate Vivado project, build bitstream and export XSA
  software  Build platform/application from generated or explicitly selected XSA
  check     Detect installed tools without building anything
Set IMU_BUILD_DIR for a separate output directory (default: .build).
"@
}

function Find-CommandPath {
    param([string[]]$Names)

    foreach ($name in $Names) {
        $command = Get-Command $name -ErrorAction SilentlyContinue
        if ($command -and $command.Path) {
            return $command.Path
        }
    }
    return $null
}

function Resolve-AmdTool {
    param(
        [string]$Override,
        [string[]]$Names,
        [string]$ToolName,
        [string[]]$InstallRoots
    )

    if ($Override) {
        if (Test-Path -LiteralPath $Override -PathType Leaf) {
            return (Resolve-Path -LiteralPath $Override).Path
        }
        $fromPath = Find-CommandPath -Names @($Override)
        if ($fromPath) {
            return $fromPath
        }
        throw "$ToolName path does not exist or is not on PATH: $Override"
    }

    $fromPath = Find-CommandPath -Names $Names
    if ($fromPath) {
        return $fromPath
    }

    foreach ($root in $InstallRoots) {
        foreach ($release in @("2026.1", "2025.2")) {
            $candidates = @(
                (Join-Path $root "$release\$ToolName\bin\$ToolName.bat"),
                (Join-Path $root "$release\$ToolName\bin\$ToolName.exe"),
                (Join-Path $root "$ToolName\$release\bin\$ToolName.bat"),
                (Join-Path $root "$ToolName\$release\bin\$ToolName.exe")
            )
            foreach ($candidate in $candidates) {
                if (Test-Path -LiteralPath $candidate -PathType Leaf) {
                    return $candidate
                }
            }
        }
    }
    return $null
}

function Invoke-LoggedCommand {
    param(
        [string]$Executable,
        [string[]]$Arguments,
        [string]$LogPath
    )

    & $Executable @Arguments 2>&1 | Tee-Object -FilePath $LogPath
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code $LASTEXITCODE. See $LogPath"
    }
}

if ($Help) {
    Show-Usage
    exit 0
}

if ($Mode -notin @("all", "quick", "vivado", "hardware", "software", "check")) {
    [Console]::Error.WriteLine("Unknown mode: $Mode")
    [Console]::Error.WriteLine((Show-Usage))
    exit 2
}

try {
    $root = $PSScriptRoot
    $buildDir = if ($env:IMU_BUILD_DIR) {
        [IO.Path]::GetFullPath($env:IMU_BUILD_DIR)
    } else {
        Join-Path $root ".build"
    }
    $env:IMU_BUILD_DIR = $buildDir
    if (-not $env:IMU_JOBS) {
        $env:IMU_JOBS = "2"
    }
    if ($env:IMU_XSA) {
        $env:IMU_XSA = [IO.Path]::GetFullPath($env:IMU_XSA)
    }

    $installRoots = @(
        "C:\Xilinx",
        "C:\AMD",
        "C:\tools\Xilinx",
        "C:\tools\AMD",
        (Join-Path $HOME "Xilinx"),
        (Join-Path $HOME "AMD")
    )
    $vivado = Resolve-AmdTool -Override $env:VIVADO -Names @("vivado.bat", "vivado.exe", "vivado") -ToolName "Vivado" -InstallRoots $installRoots
    $vitis = Resolve-AmdTool -Override $env:VITIS -Names @("vitis.bat", "vitis.exe", "vitis") -ToolName "Vitis" -InstallRoots $installRoots
    if (-not $vivado -or -not $vitis) {
        throw "Could not locate Vivado and Vitis. Install both (2025.2 or 2026.1), or set VIVADO and VITIS to their executable paths."
    }

    $vivadoOutput = (& $vivado -version 2>&1 | Out-String)
    $vitisOutput = (& $vitis -v 2>&1 | Out-String)
    $vivadoMatch = [regex]::Match($vivadoOutput, "(?i)Vivado\s+v?(\d+\.\d+)")
    $vitisMatch = [regex]::Match($vitisOutput, "(?i)Vitis\s+v?(\d+\.\d+)")
    $vivadoRelease = if ($vivadoMatch.Success) { $vivadoMatch.Groups[1].Value } else { "" }
    $vitisRelease = if ($vitisMatch.Success) { $vitisMatch.Groups[1].Value } else { "" }
    if ($vivadoRelease -ne $vitisRelease -or $vivadoRelease -notin @("2025.2", "2026.1")) {
        throw "Use a matching Vivado/Vitis 2025.2 or 2026.1 pair (found $vivadoRelease / $vitisRelease)."
    }

    Write-Output "Vivado $vivadoRelease`: $vivado"
    Write-Output "Vitis  $vitisRelease`: $vitis"
    if ($vivadoRelease -eq "2026.1") {
        Write-Output "2026.1 support is experimental; rebuilding hardware with the local toolchain."
        if ($Mode -eq "quick") { $Mode = "all" }
    }
    if ($Mode -eq "check") { exit 0 }
    if ($Mode -eq "quick") { $Mode = "all" }

    if ($Mode -ne "software" -and (Test-Path -LiteralPath (Join-Path $root "Vivado\IMU_data_transmitter\Vivado.xpr"))) {
        throw "Close Vivado and move the existing Vivado/ folder to a backup before rebuilding."
    }
    if ($Mode -notin @("vivado", "hardware") -and (Test-Path -LiteralPath (Join-Path $buildDir "vitis"))) {
        throw "Vitis workspace already exists; choose a new IMU_BUILD_DIR"
    }

    New-Item -ItemType Directory -Force -Path $buildDir | Out-Null
    Push-Location $buildDir
    try {
        if ($Mode -ne "software") {
            $hls = $env:VITIS_RUN
            if (-not $hls) {
                foreach ($name in @("vitis-run.bat", "vitis-run.exe", "vitis-run")) {
                    $candidate = Join-Path (Split-Path $vitis) $name
                    if (Test-Path -LiteralPath $candidate -PathType Leaf) { $hls = $candidate; break }
                }
            }
            if (-not $hls) { throw "Set VITIS_RUN to the matching vitis-run executable." }
            foreach ($core in @("imu_compensate", "FIR_lowpass", "IIR_lowpass")) {
                $env:IMU_HLS_CORE = $core
                Invoke-LoggedCommand -Executable $hls -Arguments @(
                    "--mode", "hls", "--tcl", (Join-Path $root "scripts\setup_hls.tcl")
                ) -LogPath "$core.log"
                if (-not (Test-Path (Join-Path $buildDir "ip\$core\component.xml"))) { throw "Missing HLS IP: $core" }
            }
            $build = if ($Mode -in @("all", "hardware")) { "1" } else { "0" }
            $tcl = Join-Path $root "scripts\setup_vivado.tcl"
            Invoke-LoggedCommand -Executable $vivado -Arguments @(
                "-mode", "batch", "-source", $tcl, "-tclargs", $buildDir, $build
            ) -LogPath "vivado_setup.log"
            if (-not (Test-Path (Join-Path $root "Vivado\IMU_data_transmitter\Vivado.xpr") -PathType Leaf) -or
                -not (Test-Path (Join-Path $root "Vivado\IMU_data_transmitter\Vivado.srcs\sources_1\bd\IMU_data_transmitter\IMU_data_transmitter.bd") -PathType Leaf)) {
                throw "Missing Vivado project or top-level block design"
            }
            if ($build -eq "1" -and -not (Test-Path "IMU_data_transmitter_wrapper.xsa" -PathType Leaf)) {
                throw "Missing rebuilt XSA"
            }
        }

        if ($Mode -notin @("vivado", "hardware")) {
            $generated = Join-Path $buildDir "IMU_data_transmitter_wrapper.xsa"
            if ($Mode -eq "all") {
                $env:IMU_XSA = $generated
            } elseif ($Mode -eq "software") {
                if (-not $env:IMU_XSA) { $env:IMU_XSA = $generated }
            }
            if (-not (Test-Path -LiteralPath $env:IMU_XSA -PathType Leaf)) {
                throw "XSA not found: $env:IMU_XSA"
            }
            Write-Output "Vitis hardware input: $env:IMU_XSA"
            $vitisScript = Join-Path $root "scripts\setup_vitis.py"
            Invoke-LoggedCommand -Executable $vitis -Arguments @("-s", $vitisScript) -LogPath "vitis_setup.log"
            if (-not (Test-Path "vitis\DataTransmitter\build\DataTransmitter.elf" -PathType Leaf)) {
                throw "Missing application ELF"
            }
        }
    } finally {
        Pop-Location
    }
    Write-Output "Setup complete: $buildDir"
} catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    exit 1
}
