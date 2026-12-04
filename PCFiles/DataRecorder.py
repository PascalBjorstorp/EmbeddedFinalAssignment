#!/usr/bin/env python3
"""Record three-second IMU UART captures from terminal keypresses."""

import argparse
import csv
from datetime import datetime
import os
from pathlib import Path
import select
import sys
import termios
import time
import tty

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


def save_capture(shape, rows):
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
            writer.writerow(CSV_COLUMNS)
            writer.writerows(rows)
    except (OSError, KeyboardInterrupt):
        path.unlink(missing_ok=True)
        raise

    print(f"Saved {len(rows)} samples to {path}", flush=True)


def record_captures(port, keyboard):
    buffer = bytearray()
    capture_started = None
    shape = None
    rows = []

    while True:
        timeout = None
        if capture_started is not None:
            timeout = max(0.0, capture_started + CAPTURE_SECONDS - time.monotonic())
        readable, _, _ = select.select([port, keyboard], [], [], timeout)

        if port in readable:
            buffer.extend(port.read(port.in_waiting or 1))
            received_at = time.monotonic()
            for sample in read_samples(buffer):
                if capture_started is not None:
                    elapsed = received_at - capture_started
                    if elapsed < CAPTURE_SECONDS:
                        rows.append((f"{elapsed:.6f}", *sample))

        if capture_started is not None and time.monotonic() - capture_started >= CAPTURE_SECONDS:
            save_capture(shape, rows)
            capture_started = None
            rows.clear()

        if keyboard in readable:
            key = os.read(keyboard, 1).lower()
            if key in (b"", b"q"):
                return
            if key in SHAPES and capture_started is None:
                shape = SHAPES[key]
                capture_started = time.monotonic()
                print(f"Recording {shape} for 3 seconds...", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="/dev/ttyUSB1", help="Serial device")
    parser.add_argument("--baud", type=int, default=115200, help="Baud rate")
    args = parser.parse_args()
    if args.baud <= 0:
        parser.error("--baud must be positive")

    try:
        import serial
    except ImportError:
        print("Install pyserial with: python3 -m pip install pyserial", file=sys.stderr)
        return 1

    try:
        with serial.Serial(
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
        ) as port:
            keyboard = sys.stdin.fileno()
            original_settings = termios.tcgetattr(keyboard) if sys.stdin.isatty() else None
            try:
                if original_settings is not None:
                    tty.setcbreak(keyboard)
                print(f"Reading {args.port} at {args.baud} baud, 8N1.")
                print("1 idle | 2 square | 3 triangle | 4 circle | 5 stroke | q quit", flush=True)
                record_captures(port, keyboard)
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
