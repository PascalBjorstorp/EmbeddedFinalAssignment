#!/usr/bin/env python3
"""Record three-second IMU UART captures from terminal keypresses."""

import argparse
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

from IMUProtocol import DEFAULT_BAUD as CRC_BAUD, Decoder, open_serial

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
LEGACY_SYNC = b"\xa5"
LEGACY_PAYLOAD = struct.Struct("<6h")
LEGACY_PACKET_SIZE = len(LEGACY_SYNC) + LEGACY_PAYLOAD.size
LEGACY_BAUD = 115200


def read_legacy_samples(buffer):
    while True:
        sync_index = buffer.find(LEGACY_SYNC)
        if sync_index == -1:
            buffer.clear()
            return

        del buffer[:sync_index]
        if len(buffer) < LEGACY_PACKET_SIZE:
            return

        sample = LEGACY_PAYLOAD.unpack_from(buffer, len(LEGACY_SYNC))
        del buffer[:LEGACY_PACKET_SIZE]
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


def record_captures(port, keyboard, *, crc=False):
    buffer = bytearray()
    decoder = Decoder() if crc else None
    capture_started = None
    shape = None
    rows = []

    while True:
        timeout = None
        if capture_started is not None:
            timeout = max(0.0, capture_started + CAPTURE_SECONDS - time.monotonic())
        readable, _, _ = select.select([port, keyboard], [], [], timeout)

        if port in readable:
            chunk = port.read(port.in_waiting or 1)
            received_at = time.monotonic()
            if decoder is None:
                buffer.extend(chunk)
                samples = read_legacy_samples(buffer)
            else:
                samples = (frame.values for frame in decoder.feed(chunk) if not frame.reset)
            for sample in samples:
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
                print(f"Recording {shape} for {CAPTURE_SECONDS:g} seconds...", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="/dev/ttyUSB1", help="Serial device")
    parser.add_argument("--crc", action="store_true", help="Use the original-design firmware with CRC framing")
    parser.add_argument("--baud", type=int, help="Baud rate (115200 by default, 4000000 with --crc)")
    args = parser.parse_args()
    if args.baud is None:
        args.baud = CRC_BAUD if args.crc else LEGACY_BAUD
    if args.baud <= 0:
        parser.error("--baud must be positive")

    try:
        import serial
    except ImportError:
        print("Install pyserial with: python3 -m pip install pyserial", file=sys.stderr)
        return 1

    try:
        with open_serial(serial, args) as port:
            keyboard = sys.stdin.fileno()
            original_settings = termios.tcgetattr(keyboard) if sys.stdin.isatty() else None
            try:
                if original_settings is not None:
                    tty.setcbreak(keyboard)
                print(f"Reading {args.port} at {args.baud} baud, 8N1.")
                print("1 idle | 2 square | 3 triangle | 4 circle | 5 stroke | q quit", flush=True)
                record_captures(port, keyboard, crc=args.crc)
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
