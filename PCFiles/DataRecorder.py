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

from IMUProtocol import IMU_RATE_HZ, Decoder, add_serial_arguments, open_serial, measure_sample_rate


DATA_DIR = Path(__file__).resolve().parents[1] / "Data" / "833Hz"
CAPTURE_SECONDS = 3.0
SHAPES = {
    b"1": "idle_hand",
    b"2": "square",
    b"3": "triangle",
    b"4": "circle",
    b"5": "stroke",
    b"6": "idle_table",
}
CSV_COLUMNS = ("time_s", "ax", "ay", "az", "gx", "gy", "gz")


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
            writer.writerow((*CSV_COLUMNS, "sequence", "host_time_s"))
            writer.writerows((f"{row[0]:.9f}", *row[1:-1], f"{row[-1]:.9f}") for row in rows)
    except (OSError, KeyboardInterrupt):
        path.unlink(missing_ok=True)
        raise

    print(f"Saved {len(rows)} samples to {path}", flush=True)


def record_captures(port, keyboard, sample_rate=IMU_RATE_HZ):
    decoder = Decoder()
    capture_started = None
    origin = None
    reported = (0, 0, 0)
    shape = None
    rows = []
    target_samples = round(CAPTURE_SECONDS * sample_rate)

    def finish_capture(reason=None):
        nonlocal capture_started, origin
        if reason:
            print(f"Capture aborted: {reason}. No CSV saved.", flush=True)
        else:
            missing = target_samples - len(rows)
            print(f"Capture: {len(rows)}/{target_samples} samples; "
                  f"{missing} missing or not received.", flush=True)
            if missing:
                print("Incomplete capture discarded. Repeat the measurement.", flush=True)
            else:
                save_capture(shape, rows)
        capture_started = None
        origin = None
        rows.clear()

    while True:
        # Sample-index time defines the capture duration; wall time is only a
        # watchdog for a stopped/disconnected stream, not a sensor timestamp.
        timeout = None if capture_started is None else max(
            0.0, capture_started + CAPTURE_SECONDS + 1.0 - time.monotonic())
        readable, _, _ = select.select([port, keyboard], [], [], timeout)

        if port in readable:
            chunk = port.read(min(port.in_waiting or 1, 65536))
            received_at = time.monotonic()
            for frame in decoder.feed(chunk):
                if frame.reset:
                    if capture_started is not None:
                        finish_capture("producer reset or backwards sequence")
                    print("New IMU stream epoch.", flush=True)
                    continue
                if capture_started is None:
                    continue
                if origin is None:
                    origin = frame.index, received_at
                index = frame.index - origin[0]
                if index >= target_samples:
                    finish_capture()
                    continue
                rows.append((index / sample_rate, *frame.values,
                             frame.sequence, received_at - origin[1]))
                if index == target_samples - 1:
                    finish_capture()

        if capture_started is not None and time.monotonic() - capture_started >= CAPTURE_SECONDS + 1.0:
            finish_capture("stream stopped before completing the sample window")

        if keyboard in readable:
            key = os.read(keyboard, 1).lower()
            if key in (b"", b"q"):
                return
            if key in SHAPES and capture_started is None:
                shape = SHAPES[key]
                capture_started = time.monotonic()
                print(f"Recording {shape} for {CAPTURE_SECONDS:g} seconds...", flush=True)
        # Print only when counts change, to avoid flooding the terminal.
        counts = (decoder.crc_errors, decoder.missing, decoder.duplicates)
        if counts != reported:
            print(f"Stream totals: CRC failures={counts[0]}, "
                  f"missing={counts[1]}, duplicates={counts[2]}", flush=True)
            reported = counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_serial_arguments(parser)
    args = parser.parse_args()
    if args.baud <= 0 or (args.sample_rate is not None and not 1 <= args.sample_rate <= 100000):
        parser.error("baud and sample rate must be positive and sample rate <= 100000")

    try:
        import serial
    except ImportError:
        print("Install pyserial with: python3 -m pip install pyserial", file=sys.stderr)
        return 1

    try:
        with open_serial(serial, args) as port:
            print("Measuring incoming IMU sample rate...", flush=True)
            measured = measure_sample_rate(port)
            if args.sample_rate is not None and abs(args.sample_rate / measured - 1) > 0.02:
                raise ValueError("Requested sample rate differs from measured rate by more than 2%.")
            sample_rate = args.sample_rate or measured
            print(f"Nominal {IMU_RATE_HZ:g} Hz; measured {measured:.2f} Hz; using {sample_rate:.2f} Hz.", flush=True)
            keyboard = sys.stdin.fileno()
            original_settings = termios.tcgetattr(keyboard) if sys.stdin.isatty() else None
            try:
                if original_settings is not None:
                    tty.setcbreak(keyboard)
                print(f"Reading {args.port} at {args.baud} baud, 8N1.")
                print(" | ".join(f"{key.decode()} {shape}" for key, shape in SHAPES.items()) + " | q quit", flush=True)
                record_captures(port, keyboard, sample_rate)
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
