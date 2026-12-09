"""Binary gesture UART decoder. Samples and results join by window-end sequence."""
import binascii
from itertools import chain
import struct

SYNC = b"\xd3\x91"
SAMPLE, RESULT, RESET, FAULT = 1, 2, 3, 4
SIZES = {SAMPLE: 49, RESULT: 13, RESET: 13, FAULT: 13}
MASK = 0xFFFFFFFF
BAUD = 4_000_000


class Decoder:
    def __init__(self):
        self.buffer = bytearray()
        self.crc_errors = 0
        self.discarded = 0

    def feed(self, data):
        self.buffer.extend(data)
        frames = []
        while len(self.buffer) >= 3:
            start = self.buffer.find(SYNC)
            if start < 0:
                keep = int(self.buffer[-1] == SYNC[0])
                self.discarded += len(self.buffer) - keep
                del self.buffer[:len(self.buffer)-keep]
                break
            self.discarded += start
            del self.buffer[:start]
            if len(self.buffer) < 3:
                break
            kind = self.buffer[2]
            size = SIZES.get(kind)
            if size is None:
                self.discarded += 1
                del self.buffer[0]
                continue
            if len(self.buffer) < size:
                break
            packet = self.buffer[:size]
            if binascii.crc_hqx(packet[:-2], 0xffff) != struct.unpack_from("<H", packet, size-2)[0]:
                self.crc_errors += 1
                self.discarded += 1
                del self.buffer[0]
                continue
            seq, value = struct.unpack_from("<II", packet, 3)
            if kind == SAMPLE:
                payload = (value, struct.unpack_from("<18h", packet, 11))
                if value != (seq*16) & MASK:
                    raise ValueError("Invalid sample source index")
            elif kind == RESULT:
                classes = tuple((value >> (3*i)) & 7 for i in range(9))
                if not value & (1 << 27) or any(c in (5,6) for c in classes):
                    raise ValueError("Invalid classification result")
                payload = (tuple(-1 if c == 7 else c for c in classes), value >> 27)
            else:
                payload = value
            frames.append((kind, seq, payload))
            del self.buffer[:size]
        return frames


def collect_recording(batches, seconds, source, progress=lambda *_: None, *, sample_callback=None):
    """Build a strict recording from timestamped, CRC-checked serial batches."""
    import numpy as np
    from recording import (Recording, WINDOW, HISTORY, NETWORKS, MODES, CLASSES,
                           DEFAULT_THRESHOLDS, hardware_settings)
    if seconds <= 0:
        raise ValueError("Recording duration must be positive")
    samples, predictions = [], []
    first = first_batch = rate = count = None
    received = 0
    pending = []
    min_rate, max_rate = 40, 60
    earliest_end = HISTORY + max(1, round(min_rate*seconds))
    deadline_missed = False
    progress("Collecting prehistory — keep still", 0)
    for stamp, frames in batches:
        notify = count is not None
        if count is None:
            frames = list(frames)
            received += sum(kind == SAMPLE for kind, _, _ in frames)
            # Batch arrival timestamps correspond to the last sample received.
            if received and first_batch is None:
                first_batch = stamp, received
            elif first_batch is not None and received >= HISTORY and received-first_batch[1] >= HISTORY//2:
                rate = (received-first_batch[1])/max(stamp-first_batch[0], 1e-9)
                if not min_rate <= rate <= max_rate:
                    raise ValueError(f"Unexpected decimated IMU rate: {rate:.2f} Hz")
                count = max(1, round(seconds*rate))
                frames = chain(pending, frames)
                pending = []
                progress("Recording — start gestures", 0)
        end = HISTORY+count if count is not None else None
        for kind, seq, payload in frames:
            offset = (seq-first) & MASK if first is not None else 0
            # Hold the tail until we know which sequences belong to the capture.
            if end is None and (pending or earliest_end <= offset < 0x80000000):
                pending.append((kind, seq, payload))
                continue
            if kind == FAULT:
                if end is not None and end <= offset < 0x80000000:
                    continue
                raise ValueError(f"FPGA stream fault 0x{payload:08X} at {seq}")
            if kind == RESET:
                if first is not None:
                    raise ValueError("FPGA reset during recording")
                continue
            if kind == SAMPLE:
                if first is None:
                    first = seq
                if len(samples) == end:
                    continue
                if offset != len(samples):
                    raise ValueError(f"Missing or duplicate IMU sample at {seq}")
                samples.append(payload[1])
                if sample_callback is not None and notify:
                    sample_callback(len(samples)-HISTORY-1, rate)
                if notify and len(samples) % 10 == 0:
                    progress("Recording", min(99, int(100*(len(samples)-HISTORY)/count)))
            elif kind == RESULT and first is not None:
                if offset < HISTORY or offset >= 0x80000000:
                    continue
                index = offset-HISTORY
                if count is not None and index >= count:
                    continue
                if index != len(predictions):
                    raise ValueError(f"Missing or duplicate NN result for window {seq}")
                classes, status = payload
                deadline_missed |= bool(status & 2)
                if status & 4:
                    raise ValueError("Inference scheduler reported a fault")
                predictions.append(classes)
        if len(samples) == end:
            if len(predictions) == count:
                break
            progress("Waiting for final FPGA classifications", 99)
    if count is None or len(samples) != HISTORY+count or len(predictions) != count:
        raise ValueError(f"Incomplete FPGA recording: {len(samples)} samples, {len(predictions)} result frames")

    _, _, mu, gain = hardware_settings()
    metadata = dict(format=1, window=WINDOW, rate_hz=rate, source=source,
                    source_kind="FPGA UART", sequence_verified=True,
                    first_sample_sequence=first, first_window_sequence=(first+HISTORY)&MASK,
                    classes=CLASSES, networks=NETWORKS, modes=MODES,
                    thresholds=DEFAULT_THRESHOLDS.tolist(), deadline_missed=deadline_missed,
                    models={name: {"execution": "FPGA", "model_id_verified": False}
                            for i,name in enumerate(NETWORKS) if any(any(c>=0 for c in frame[3*i:3*i+3]) for frame in predictions)},
                    normalization={"mu_q6":mu.tolist(), "gain_q20":gain.tolist(),
                                   "source":"repository settings, not hardware readback"})
    progress("Recording complete", 100)
    return Recording(np.asarray(samples,dtype=np.int16).reshape(-1,3,6),
                     (np.arange(len(samples))-HISTORY)/rate,
                     np.asarray(predictions,dtype=np.int8).reshape(-1,3,3),metadata).validate()


def capture_serial(port, seconds, progress=lambda *_: None, *, sample_callback=None):
    import time
    import serial

    decoder = Decoder()
    def batches(link):
        deadline = time.monotonic()+seconds+12
        started = False
        while time.monotonic() < deadline:
            data = link.read(min(link.in_waiting or 1,65536))
            if not data:
                continue
            before = (decoder.crc_errors, decoder.discarded)
            frames = decoder.feed(data)
            if started and before != (decoder.crc_errors, decoder.discarded):
                raise ValueError("UART framing/CRC error during recording")
            started |= any(kind == SAMPLE for kind, _, _ in frames)
            yield time.monotonic(), frames
    with serial.Serial(port, BAUD, timeout=.05, exclusive=True) as link:
        link.reset_input_buffer()
        return collect_recording(batches(link), seconds, port, progress, sample_callback=sample_callback)
