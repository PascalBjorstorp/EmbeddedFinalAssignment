#!/usr/bin/env python3
"""Record three-second IMU UART captures from terminal keypresses."""

import argparse
from binascii import crc_hqx
import csv
from datetime import datetime
import os
from pathlib import Path
import select
import struct
import sys
import termios
import time
import tty
from typing import NamedTuple

from DataVisualizer import PACKET_SIZE, PAYLOAD, SYNC_BYTE


DATA_DIR = Path(__file__).resolve().parents[1] / "Data"
CAPTURE_SECONDS = 3.0
SHAPES = {
    b"1": "idle",
    b"2": "square",
    b"3": "triangle",
    b"4": "circle",
    b"5": "stroke",
}
CSV_COLUMNS = ("time_s", "ax", "ay", "az", "gx", "gy", "gz")
RATE_TEST_BAUD = 460800
RATE_TEST_SYNC = b"\xa5\x5a"
RATE_TEST_FRAME = struct.Struct("<2sBBIHI6hH")
RATE_TEST_COLUMNS = CSV_COLUMNS + (
    "sample_index", "odr_hz", "mode", "preset", "timestamp_us", "sample_time_s",
)


class RateTestSample(NamedTuple):
    axes: tuple[int, ...]
    sample_index: int
    odr_hz: int
    mode: int
    preset: int
    timestamp_us: int


def read_samples(buffer):
    while True:
        sync_index = buffer.find(SYNC_BYTE)
        if sync_index == -1:
            buffer.clear()
            return

        del buffer[:sync_index]
        if len(buffer) < PACKET_SIZE:
            return

        sample = PAYLOAD.unpack_from(buffer, 1)
        del buffer[:PACKET_SIZE]
        yield sample


def read_rate_test_samples(buffer):
    while True:
        sync_index = buffer.find(RATE_TEST_SYNC)
        if sync_index == -1:
            buffer[:] = buffer[-1:] if buffer.endswith(RATE_TEST_SYNC[:1]) else b""
            return

        del buffer[:sync_index]
        if len(buffer) < RATE_TEST_FRAME.size:
            return

        frame = buffer[:RATE_TEST_FRAME.size]
        _, version, flags, sample_index, odr_hz, timestamp_us, *values = (
            RATE_TEST_FRAME.unpack(frame)
        )
        if version != 2 or crc_hqx(frame[2:-2], 0xFFFF) != values[-1]:
            del buffer[0]
            continue

        del buffer[:RATE_TEST_FRAME.size]
        yield RateTestSample(tuple(values[:-1]), sample_index, odr_hz,
                             flags & 0x03, (flags >> 2) & 0x07, timestamp_us)


def rate_test_rows(rows):
    previous_ticks = None
    previous_receive_s = 0.0
    elapsed_us = 0
    for receive_s, sample in rows:
        if previous_ticks is not None:
            step_us = (sample.timestamp_us - previous_ticks) & 0xFFFFFFFF
            if step_us >= 0x80000000:
                # The FPGA restarted during the capture. Bridge that clock reset
                # with the receive interval and keep the original ticks in the CSV.
                step_us = round((receive_s - previous_receive_s) * 1_000_000)
            elapsed_us += step_us
        previous_ticks = sample.timestamp_us
        previous_receive_s = receive_s
        yield (f"{receive_s:.6f}", *sample.axes, sample.sample_index, sample.odr_hz,
               sample.mode, sample.preset, sample.timestamp_us, f"{elapsed_us / 1e6:.6f}")


def save_capture(shape, rows, rate_test=False):
    if not rows:
        print(f"No IMU samples received for {shape}.", flush=True)
        return

    folder = DATA_DIR / shape
    folder.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = folder / f"{shape}_{timestamp}.csv"
    output = path.open("x", newline="", encoding="utf-8")
    try:
        with output:
            writer = csv.writer(output)
            writer.writerow(RATE_TEST_COLUMNS if rate_test else CSV_COLUMNS)
            writer.writerows(rate_test_rows(rows) if rate_test else rows)
    except (OSError, KeyboardInterrupt):
        path.unlink(missing_ok=True)
        raise

    print(f"Saved {len(rows)} samples to {path}", flush=True)


def draw_progress(shape, elapsed, duration, *, complete=False):
    fraction = elapsed / duration
    filled = int(24 * fraction)
    bar = "#" * filled + "-" * (24 - filled)
    print(f"\rRecording {shape} [{bar}] {fraction:4.0%}  {int(elapsed):2d}/{duration:g} s",
          end="\n" if complete else "", flush=True)


def record_captures(port, keyboard, rate_test=False, *,
                    capture_seconds=CAPTURE_SECONDS, show_progress=False):
    buffer = bytearray()
    capture_started = None
    shape = None
    rows = []
    progress_second = 0
    decode = read_rate_test_samples if rate_test else read_samples

    while True:
        timeout = None
        if capture_started is not None:
            elapsed = time.monotonic() - capture_started
            wake_after = capture_seconds
            if show_progress:
                wake_after = min(wake_after, progress_second + 1)
            timeout = max(0.0, wake_after - elapsed)
        readable, _, _ = select.select([port, keyboard], [], [], timeout)

        if port in readable:
            buffer.extend(port.read(port.in_waiting or 1))
            received_at = time.monotonic()
            for sample in decode(buffer):
                if capture_started is not None:
                    elapsed = received_at - capture_started
                    if elapsed < capture_seconds:
                        if rate_test:
                            rows.append((elapsed, sample))
                        else:
                            rows.append((f"{elapsed:.6f}", *sample))

        if capture_started is not None:
            elapsed = time.monotonic() - capture_started
            if elapsed >= capture_seconds:
                if show_progress:
                    draw_progress(shape, capture_seconds, capture_seconds, complete=True)
                save_capture(shape, rows, rate_test)
                capture_started = None
                rows.clear()
            elif show_progress and int(elapsed) > progress_second:
                progress_second = int(elapsed)
                draw_progress(shape, progress_second, capture_seconds)

        if keyboard in readable:
            key = os.read(keyboard, 1).lower()
            if key in (b"", b"q"):
                if show_progress and capture_started is not None:
                    print(flush=True)
                return
            if key in SHAPES and capture_started is None:
                shape = SHAPES[key]
                capture_started = time.monotonic()
                if show_progress:
                    progress_second = 0
                    draw_progress(shape, 0, capture_seconds)
                else:
                    print(f"Recording {shape} for {capture_seconds:g} seconds...", flush=True)


def main(*, capture_seconds=CAPTURE_SECONDS, show_progress=False):
    parser = argparse.ArgumentParser(
        description=f"Record {capture_seconds:g}-second IMU UART captures from terminal keypresses."
    )
    parser.add_argument("--port", default="/dev/ttyUSB1", help="Serial device")
    parser.add_argument("--rate-test", action="store_true", help="Read the frequency-test firmware")
    parser.add_argument("--baud", type=int, help="Baud rate (115200 legacy, 460800 rate test)")
    args = parser.parse_args()
    baud = args.baud if args.baud is not None else (RATE_TEST_BAUD if args.rate_test else 115200)
    if baud <= 0:
        parser.error("--baud must be positive")

    try:
        import serial
    except ImportError:
        print("Install pyserial with: python3 -m pip install pyserial", file=sys.stderr)
        return 1

    try:
        with serial.Serial(
            args.port,
            baud,
            timeout=0,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            xonxoff=False,
            rtscts=False,
            dsrdtr=False,
            exclusive=True,
        ) as port:
            keyboard = sys.stdin.fileno()
            original_settings = termios.tcgetattr(keyboard) if sys.stdin.isatty() else None
            try:
                if original_settings is not None:
                    tty.setcbreak(keyboard)
                print(f"Reading {args.port} at {baud} baud, 8N1.")
                print("1 idle | 2 square | 3 triangle | 4 circle | 5 stroke | q quit", flush=True)
                record_captures(port, keyboard, args.rate_test,
                                capture_seconds=capture_seconds,
                                show_progress=show_progress and sys.stdout.isatty())
            finally:
                if original_settings is not None:
                    termios.tcsetattr(keyboard, termios.TCSADRAIN, original_settings)
    except KeyboardInterrupt:
        print("\nStopped.")
    except (OSError, ValueError, termios.error) as exc:
        print(f"Recording error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
