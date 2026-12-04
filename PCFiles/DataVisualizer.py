#!/usr/bin/env python3
"""
Live IMU UART plotter.

Binary packet format:
    0xA5
    AX low, AX high
    AY low, AY high
    AZ low, AZ high
    GX low, GX high
    GY low, GY high
    GZ low, GZ high

All six values are little-endian signed int16.
"""

import argparse
from collections import deque
import struct
import sys
import time

STANDARD_GRAVITY = 9.80665
ACCEL_G_PER_LSB = 0.000122
ACCEL_MPS2_PER_LSB = ACCEL_G_PER_LSB * STANDARD_GRAVITY
GYRO_DPS_PER_LSB = 0.00875

SYNC_BYTE = 0xA5
PAYLOAD = struct.Struct("<hhhhhh")
PACKET_SIZE = 1 + PAYLOAD.size
IMU_RATE_HZ = 833.0


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="/dev/ttyUSB1", help="Serial device")
    parser.add_argument("--baud", type=int, default=115200, help="Baud rate")
    parser.add_argument(
        "--sample-rate",
        type=float,
        default=IMU_RATE_HZ,
        help="Sample rate used for timestamps (default: 833 Hz)",
    )
    parser.add_argument(
        "--window",
        type=float,
        default=10.0,
        help="Visible history in seconds (default: 10)",
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="Plot raw signed int16 readings",
    )
    args = parser.parse_args()

    if args.baud <= 0:
        parser.error("--baud must be positive")
    if args.sample_rate <= 0:
        parser.error("--sample-rate must be positive")
    if not 0 < args.window <= 3600:
        parser.error("--window must be between 0 and 3600 seconds")

    return args


class LivePlot:
    def __init__(self, port, args, plt, serial_error=OSError):
        self.port = port
        self.args = args
        self.serial_error = serial_error

        self.start = time.monotonic()
        self.last_rx = None
        self.failed = False
        self.total_samples = 0
        self.discarded_bytes = 0

        self.rx_buffer = bytearray()
        self.history = deque(maxlen=200_000)

        self.fig, (self.gyro_ax, self.acc_ax) = plt.subplots(
            2,
            1,
            figsize=(13, 8),
            sharex=True,
            constrained_layout=True,
        )
        self.fig.canvas.manager.set_window_title("IMU Live Readings")

        self.gyro_ax.set_title("Angular velocity")
        self.gyro_ax.set_ylabel(
            "Angular velocity (deg/s)"
            if not self.args.raw
            else "Raw signed int16"
        )

        self.acc_ax.set_title("Acceleration")
        self.acc_ax.set_xlabel("Sample time (s)")
        self.acc_ax.set_ylabel(
            "Acceleration (m/s²)"
            if not self.args.raw
            else "Raw signed int16"
        )

        for axis in (self.gyro_ax, self.acc_ax):
            axis.grid(True, alpha=0.3)

        self.gyro_lines = [
            self.gyro_ax.plot([], [], label=label, linewidth=1.2)[0]
            for label in ("GX", "GY", "GZ")
        ]
        self.acc_lines = [
            self.acc_ax.plot([], [], label=label, linewidth=1.2)[0]
            for label in ("AX", "AY", "AZ")
        ]

        self.gyro_ax.legend(loc="upper right")
        self.acc_ax.legend(loc="upper right")

        waiting = "Waiting for binary UART packets..."
        self.gyro_status = self.gyro_ax.text(
            0.01,
            0.98,
            waiting,
            transform=self.gyro_ax.transAxes,
            va="top",
        )
        self.acc_status = self.acc_ax.text(
            0.01,
            0.98,
            waiting,
            transform=self.acc_ax.transAxes,
            va="top",
        )

        self.fig.canvas.mpl_connect("close_event", self._close)

    def _close(self, _event):
        if self.port.is_open:
            self.port.close()

    def _convert(self, sample):
        ax, ay, az, gx, gy, gz = sample

        if self.args.raw:
            return ax, ay, az, gx, gy, gz

        return (
            ax * ACCEL_MPS2_PER_LSB,
            ay * ACCEL_MPS2_PER_LSB,
            az * ACCEL_MPS2_PER_LSB,
            gx * GYRO_DPS_PER_LSB,
            gy * GYRO_DPS_PER_LSB,
            gz * GYRO_DPS_PER_LSB,
        )

    def _read_serial(self, wall_now):
        try:
            amount = min(self.port.in_waiting, 65536)
            if amount:
                self.rx_buffer.extend(self.port.read(amount))
        except (OSError, self.serial_error) as exc:
            self.failed = True
            self.port.close()
            message = f"Serial disconnected: {exc}"
            self.gyro_status.set_text(message)
            self.acc_status.set_text(message)
            print(message, file=sys.stderr)
            return

        while True:
            try:
                sync_index = self.rx_buffer.index(SYNC_BYTE)
            except ValueError:
                self.discarded_bytes += len(self.rx_buffer)
                self.rx_buffer.clear()
                return

            if sync_index > 0:
                self.discarded_bytes += sync_index
                del self.rx_buffer[:sync_index]

            if len(self.rx_buffer) < PACKET_SIZE:
                return

            sample = PAYLOAD.unpack_from(self.rx_buffer, 1)
            del self.rx_buffer[:PACKET_SIZE]

            sample_time = self.total_samples / self.args.sample_rate
            self.history.append((sample_time, *self._convert(sample)))
            self.total_samples += 1
            self.last_rx = wall_now

    def _trim_history(self, plot_now):
        left = max(0.0, plot_now - self.args.window)

        while len(self.history) > 1 and self.history[1][0] < left:
            self.history.popleft()

        return left

    @staticmethod
    def _autoscale_y(axis, values, raw):
        if not values:
            return

        minimum = min(values)
        maximum = max(values)

        if minimum == maximum:
            padding = max(abs(minimum) * 0.1, 1.0 if raw else 1e-3)
        else:
            padding = max(
                0.1 * (maximum - minimum),
                1.0 if raw else 1e-3,
            )

        axis.set_ylim(minimum - padding, maximum + padding)

    @staticmethod
    def _set_xyz(lines, timestamps, xyz):
        for line, values in zip(lines, xyz):
            line.set_data(timestamps, values)

    def update(self, _frame):
        if self.failed or not self.port.is_open:
            return ()

        wall_now = time.monotonic() - self.start
        self._read_serial(wall_now)

        if self.history:
            plot_now = self.history[-1][0]
            left = self._trim_history(plot_now)
            rows = list(self.history)

            timestamps = [row[0] for row in rows]
            acceleration = [
                [row[1 + axis] for row in rows] for axis in range(3)
            ]
            gyroscope = [
                [row[4 + axis] for row in rows] for axis in range(3)
            ]

            self._set_xyz(
                self.acc_lines,
                timestamps,
                acceleration,
            )
            self._set_xyz(
                self.gyro_lines,
                timestamps,
                gyroscope,
            )

            right = max(self.args.window, plot_now)
            self.gyro_ax.set_xlim(left, right)
            self.acc_ax.set_xlim(left, right)

            self._autoscale_y(
                self.acc_ax,
                sum(acceleration, []),
                self.args.raw,
            )
            self._autoscale_y(
                self.gyro_ax,
                sum(gyroscope, []),
                self.args.raw,
            )

            ax, ay, az = (
                acceleration[0][-1],
                acceleration[1][-1],
                acceleration[2][-1],
            )
            gx, gy, gz = (
                gyroscope[0][-1],
                gyroscope[1][-1],
                gyroscope[2][-1],
            )

            if self.args.raw:
                self.acc_status.set_text(
                    f"AX {ax:.0f}  AY {ay:.0f}  AZ {az:.0f}   "
                    f"Samples {self.total_samples}"
                )
                self.gyro_status.set_text(
                    f"GX {gx:.0f}  GY {gy:.0f}  GZ {gz:.0f}   "
                    f"Samples {self.total_samples}"
                )
            else:
                self.acc_status.set_text(
                    f"AX {ax:+.3f}  AY {ay:+.3f}  AZ {az:+.3f} m/s²   "
                    f"Samples {self.total_samples}"
                )
                self.gyro_status.set_text(
                    f"GX {gx:+.2f}  GY {gy:+.2f}  GZ {gz:+.2f} deg/s   "
                    f"Samples {self.total_samples}"
                )

        elif self.last_rx is None or wall_now - self.last_rx > 2:
            message = (
                "No complete IMU packets received yet   "
                f"Discarded bytes: {self.discarded_bytes}"
            )
            self.gyro_status.set_text(message)
            self.acc_status.set_text(message)

        return ()


def main():
    args = arguments()

    try:
        import serial
        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation
    except ImportError as exc:
        print(
            f"Missing dependency: {exc}\n"
            "Install with: pip install pyserial matplotlib",
            file=sys.stderr,
        )
        return 1

    try:
        port = serial.Serial(
            args.port,
            args.baud,
            timeout=0,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            xonxoff=False,
            rtscts=False,
            dsrdtr=False,
            exclusive=True,
        )
    except (serial.SerialException, OSError, ValueError) as exc:
        print(
            f"Cannot open {args.port}: {exc}\n"
            "Stop any other serial reader first and check device permissions.",
            file=sys.stderr,
        )
        return 1

    print(f"Reading {args.port} at {args.baud} baud, 8N1.")
    print("Packet: A5 + six little-endian signed int16 readings")
    print(f"Sample timestamps: {args.sample_rate:g} Hz")

    try:
        plot = LivePlot(port, args, plt, serial.SerialException)
        animation = FuncAnimation(
            plot.fig,
            plot.update,
            interval=1000.0 / 60.0,
            cache_frame_data=False,
            blit=False,
        )
        plt.show()
        del animation
    except KeyboardInterrupt:
        pass
    finally:
        if port.is_open:
            port.close()
        plt.close("all")

    return 0


if __name__ == "__main__":
    sys.exit(main())
