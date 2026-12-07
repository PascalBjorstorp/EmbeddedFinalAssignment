#!/usr/bin/env python3
"""Record 60-second IMU UART captures for analysis."""

import sys

from DataRecorder import main


if __name__ == "__main__":
    sys.exit(main(capture_seconds=60, show_progress=True))
