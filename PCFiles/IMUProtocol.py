"""Shared binary UART framing, CRC checking and sequence-based sample timing."""
import binascii
from dataclasses import dataclass
import struct
import re
import select
import time
from statistics import median

DEFAULT_BAUD = 4_000_000
IMU_RATE_HZ = 833.0  # Nominal sensor ODR; actual rate is measured on connection.
SYNC_BYTE = 0xA5
RESET_BYTE = 0x5A
BODY = struct.Struct("<BIhhhhhh")
CRC = struct.Struct("<H")
PACKET_SIZE = BODY.size + CRC.size
MASK = 0xFFFFFFFF
SYNC_PATTERN = re.compile(rb"[\xa5\x5a]")


def encode_packet(sequence, values=(0, 0, 0, 0, 0, 0), reset=False):
    """Reference encoder for synthetic tests; matches imu_stream.h."""
    body = BODY.pack(RESET_BYTE if reset else SYNC_BYTE, sequence & MASK, *values)
    return body + CRC.pack(binascii.crc_hqx(body, 0xFFFF))


@dataclass(frozen=True, slots=True)
class Frame:
    sequence: int
    index: int
    values: tuple
    reset: bool = False


class Decoder:
    def __init__(self):
        self.buffer = bytearray()
        self.discarded_bytes = 0
        self.crc_errors = 0
        self.missing = 0
        self.duplicates = 0
        self.resets = 0
        self.last = None
        self.index = -1

    def feed(self, data):
        """Decode arbitrary chunks, retaining partial frames across reads."""
        self.buffer.extend(data)
        offset = 0
        frames = []
        buf = self.buffer
        while offset < len(buf):
            start = offset
            if buf[start] not in (SYNC_BYTE, RESET_BYTE):
                match = SYNC_PATTERN.search(buf, start)
                offset = match.start() if match else len(buf)
                self.discarded_bytes += offset - start
                start = offset
            if len(buf) - start < PACKET_SIZE:
                break
            body = buf[start:start + BODY.size]
            expected = CRC.unpack_from(buf, start + BODY.size)[0]
            if binascii.crc_hqx(body, 0xFFFF) != expected:
                self.crc_errors += 1
                self.discarded_bytes += 1
                offset += 1
                continue
            decoded = BODY.unpack(body)
            kind, seq, values = decoded[0], decoded[1], decoded[2:]
            if kind == RESET_BYTE and any(values):
                self.discarded_bytes += 1
                offset += 1
                continue
            offset += PACKET_SIZE
            if kind == RESET_BYTE:
                self.resets += 1
                self.last = (seq - 1) & MASK
                self.index = -1
                frames.append(Frame(seq, -1, (), True))
                continue

            if self.last is None:
                self.index = 0
            else:
                delta = (seq - self.last) & MASK
                if delta == 0:
                    self.duplicates += 1
                    continue
                if delta >= 0x80000000:
                    # UART is ordered. A backwards discontinuity without a
                    # valid reset marker still invalidates the capture epoch.
                    self.resets += 1
                    frames.append(Frame(seq, -1, (), True))
                    self.index = 0
                else:
                    self.missing += delta - 1
                    self.index += delta
            self.last = seq
            frames.append(Frame(seq, self.index, values))

        del buf[:offset]
        return frames


def add_serial_arguments(parser):
    """Common serial options for the recorder and live plotter."""
    parser.add_argument("--port", default="/dev/ttyUSB1", help="Serial device")
    parser.add_argument("--baud", type=int, default=DEFAULT_BAUD, help="Baud rate")
    parser.add_argument("--sample-rate", type=float, default=None,
                        help="Override measured sample rate in Hz (default: automatic)")


def open_serial(serial, args):
    """Open the same 8N1 link for both PC programs."""
    return serial.Serial(args.port, args.baud, timeout=0, exclusive=True)


def measure_sample_rate(port, duration=2.0, timeout=8.0):
    """Estimate producer rate from CRC-checked sequences and host batch arrivals."""
    decoder = Decoder()
    points = []
    baseline = None
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not select.select([port], [], [], min(0.1, max(0, deadline - time.monotonic())))[0]:
            continue
        chunk = port.read(min(port.in_waiting or 1, 65536))
        stamp = time.monotonic()
        frames = decoder.feed(chunk)
        for frame in frames:
            if frame.reset:
                points.clear()
                baseline = None
            elif frame is frames[-1]:
                if not points:
                    # Opening mid-frame can produce a false sync candidate.
                    # Measure errors only after the first valid batch.
                    baseline = (decoder.missing, decoder.crc_errors, decoder.duplicates)
                points.append((stamp, frame.index))
        if len(points) < 8 or points[-1][0] - points[0][0] < duration:
            continue
        # Long-baseline median slopes suppress USB delivery jitter.
        stride = max(1, len(points) // 24)
        subset = points[::stride]
        slopes = [(j[1]-i[1])/(j[0]-i[0]) for n, i in enumerate(subset)
                  for j in subset[n+1:] if j[0]-i[0] >= duration/2]
        if not slopes:
            continue
        rate = median(slopes)
        if (decoder.missing, decoder.crc_errors, decoder.duplicates) != baseline:
            raise ValueError("Stream errors during rate measurement; check FPGA and UART.")
        if abs(rate / IMU_RATE_HZ - 1) > 0.15:
            raise ValueError(f"Measured {rate:.1f} Hz, expected nominal {IMU_RATE_HZ:g} Hz; check FPGA bitstream.")
        return rate
    raise ValueError("Cannot measure IMU rate: no stable stream. Check sensor, FPGA and reset.")
