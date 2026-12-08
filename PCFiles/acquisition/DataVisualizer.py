#!/usr/bin/env python3
"""
Live IMU UART plotter.

Binary packet format:
    0xA5, uint32 sequence, AX AY AZ GX GY GZ, CRC16
    0x5A marks a new stream epoch with the same frame layout.

All six values are little-endian signed int16.
"""

import argparse
from collections import deque
from itertools import islice
import sys
import time

import numpy as np

from IMUProtocol import Decoder, add_serial_arguments, open_serial, measure_sample_rate

STANDARD_GRAVITY = 9.80665
ACCEL_G_PER_LSB = 0.000122
ACCEL_MPS2_PER_LSB = ACCEL_G_PER_LSB * STANDARD_GRAVITY
GYRO_DPS_PER_LSB = 0.00875



def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    add_serial_arguments(parser)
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
    parser.add_argument("--compensated", action="store_true",
                        help="UART contains compensated FIR/IIR Q6 physical values (SW=01/10)")
    args = parser.parse_args()

    if args.baud <= 0:
        parser.error("--baud must be positive")
    if args.sample_rate is not None and args.sample_rate <= 0:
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

        self.decoder = Decoder()
        self.history = deque(maxlen=200_000)

        self.fig, (self.gyro_ax, self.acc_ax) = plt.subplots(
            2,
            1,
            figsize=(13, 8),
            sharex=True,
            constrained_layout=True,
        )
        self.fig.canvas.manager.set_window_title("IMU Live Readings")

        self.acc_ax.set_xlabel("Sample time (s)")
        self.panels = []
        for axis, title, unit, prefix, scale, precision in (
            (self.gyro_ax, "Angular velocity", "deg/s", "G", GYRO_DPS_PER_LSB, 2),
            (self.acc_ax, "Acceleration", "m/s²", "A", ACCEL_MPS2_PER_LSB, 3),
        ):
            if args.compensated:
                scale = 1/64
                if prefix == "A":
                    title = "Linear acceleration"
            axis.set_title(title)
            axis.set_ylabel("Raw signed int16" if args.raw else f"{title} ({unit})")
            axis.grid(True, alpha=0.3)
            lines = [axis.plot([], [], label=prefix + name, linewidth=1.2)[0] for name in "XYZ"]
            axis.legend(loc="upper right")
            status = axis.text(0.01, 0.98, "Waiting for binary UART packets...",
                               transform=axis.transAxes, va="top")
            self.panels.append((axis, lines, status, prefix, scale, precision, unit))

        self.fig.canvas.mpl_connect("close_event", self._close)

    def _close(self, _event):
        if self.port.is_open:
            self.port.close()

    def _read_serial(self, wall_now):
        try:
            amount = min(self.port.in_waiting, 65536)
            if not amount:
                return
            chunk = self.port.read(amount)
        except (OSError, self.serial_error) as exc:
            self.failed = True
            self.port.close()
            message = f"Serial disconnected: {exc}"
            for _, _, status, *_ in self.panels:
                status.set_text(message)
            print(message, file=sys.stderr)
            return

        for frame in self.decoder.feed(chunk):
            if frame.reset:
                self.history.clear()
                continue
            sample_time = frame.index / self.args.sample_rate
            self.history.append((sample_time, *frame.values))
            self.total_samples += 1
            self.last_rx = wall_now

    def _trim_history(self, plot_now):
        left = max(0.0, plot_now - self.args.window)

        while len(self.history) > 1 and self.history[1][0] < left:
            self.history.popleft()

        return left

    def update(self, _frame):
        if self.failed or not self.port.is_open:
            return ()

        wall_now = time.monotonic() - self.start
        self._read_serial(wall_now)
        if self.failed:
            return ()

        if self.history:
            plot_now = self.history[-1][0]
            left = self._trim_history(plot_now)
            stride = max(1, (len(self.history) + 3999) // 4000)
            rows = list(islice(self.history, 0, None, stride))
            if rows[-1] is not self.history[-1]:
                rows.append(self.history[-1])
            data = np.asarray(rows, dtype=float)
            timestamps = data[:, 0]
            right = max(self.args.window, plot_now)
            stats = (f"Samples {self.total_samples} | Lost {self.decoder.missing} | "
                     f"CRC {self.decoder.crc_errors} | Dup {self.decoder.duplicates}")

            self.acc_ax.set_xlim(left, right)
            for (axis, lines, status, prefix, scale, precision, unit), channels in zip(
                    self.panels, (data[:, 4:7], data[:, 1:4])):
                if not self.args.raw:
                    channels *= scale
                for line, values in zip(lines, channels.T):
                    line.set_data(timestamps, values)
                minimum, maximum = channels.min(), channels.max()
                span = maximum - minimum if minimum != maximum else abs(minimum)
                padding = max(span * 0.1, 1.0 if self.args.raw else 1e-3)
                axis.set_ylim(minimum - padding, maximum + padding)
                fmt = ".0f" if self.args.raw else f"+.{precision}f"
                readings = "  ".join(f"{prefix}{name} {value:{fmt}}"
                                     for name, value in zip("XYZ", channels[-1]))
                status.set_text(f"{readings}{'' if self.args.raw else ' ' + unit}   {stats}")
        if self.last_rx is None or wall_now - self.last_rx > 2:
            message = ("No recent complete IMU packets   "
                       f"Discarded bytes: {self.decoder.discarded_bytes}")
            for _, _, status, *_ in self.panels:
                status.set_text(message)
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
        port = open_serial(serial, args)
        try:
            print("Measuring incoming IMU sample rate...", flush=True)
            measured = measure_sample_rate(port)
            if args.sample_rate is not None and abs(args.sample_rate / measured - 1) > 0.02:
                raise ValueError("Requested sample rate differs from measured rate by more than 2%.")
            args.sample_rate = args.sample_rate or measured
        except (OSError, ValueError):
            port.close()
            raise
    except (serial.SerialException, OSError, ValueError) as exc:
        print(
            f"Cannot open {args.port}: {exc}\n"
            "Stop any other serial reader first and check device permissions.",
            file=sys.stderr,
        )
        return 1

    print(f"Reading {args.port} at {args.baud} baud, 8N1.")
    print("Packet: A5 + uint32 sequence + six int16 + CRC16")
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
