#!/usr/bin/env python3
"""Guided raw IMU calibration and filter-design recordings. No NN training."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import select
import shlex
import sys
import time

import numpy as np
from DataRecorder import CSV_COLUMNS, LEGACY_BAUD, LEGACY_PACKET_SIZE, LEGACY_PAYLOAD
from IMUProtocol import DEFAULT_BAUD, Decoder, open_serial

ROOT = Path(__file__).resolve().parents[1] / "Data" / "calibration"
G_PER_COUNT = 0.000122
DPS_PER_COUNT = 0.00875
STAGES = ("pose", "table", "hand", "rotation", "gesture")


def phase(label, seconds, cue):
    return {"label": label, "seconds": seconds, "cue": cue}


def plan(args):
    tasks = []

    def add(stage, name, rep, setup, phases, **meta):
        if stage in args.stages:
            tasks.append(dict(id=f"{name}_{rep:02d}", stage=stage, name=name,
                              repetition=rep, setup=setup, phases=phases, **meta))

    for rep in range(1, args.pose_reps + 1):
        for axis in "xyz":
            for sign in (1, -1):
                pose = ("+" if sign > 0 else "-") + axis.upper()
                add("pose", f"pose_{'pos' if sign > 0 else 'neg'}{axis}", rep,
                    f"Support the IMU so its {pose} axis points vertically UP. "
                    "Do not touch it during recording. Use a rigid support.",
                    [phase("stationary", 10, "Keep completely still")],
                    axis=axis, sign=sign)
    for rep in range(1, args.table_reps + 1):
        add("table", "idle_table", rep,
            "Rest the IMU on a rigid table, away from vibration. Do not touch it.",
            [phase("stationary", 60, "Leave the IMU completely still")])
    for rep in range(1, args.hand_reps + 1):
        add("hand", "idle_hand", rep,
            "Hold the IMU naturally; vary grip/orientation between repetitions. "
            "No deliberate motion.",
            [phase("handheld_idle", 10, "Hold still naturally")])
    for rep in range(1, args.rotation_reps + 1):
        for axis in "xyz":
            for speed in ("slow", "fast"):
                add("rotation", f"rotation_{axis}_{speed}", rep,
                    f"Rotate about sensor {axis.upper()} as close to its sensing "
                    "location as possible. Support it to minimize translation.",
                    [phase("stationary_before", 3, "Hold still"),
                     phase("rotation", 6, f"Rotate about {axis.upper()} {'slowly' if speed == 'slow' else 'quickly'}; "
                           "then return to the initial pose"),
                     phase("stationary_after", 3, "STOP and hold still")],
                    axis=axis, speed=speed)
    for rep in range(1, args.gesture_reps + 1):
        for shape in ("circle", "square", "triangle", "stroke"):
            phases = [phase("idle_before", 3, "Hold still")]
            for j in range(1, args.gestures_per_block + 1):
                phases += [phase(f"{shape}_{j}", 3, f"GO: draw ONE {shape}"),
                           phase(f"idle_{j}", 3, "STOP and hold still")]
            add("gesture", f"filter_{shape}", rep,
                f"Hold the IMU as for gesture recognition. Draw {shape}s only "
                "on GO cues. Vary natural orientation/size/speed between blocks.",
                phases, gesture=shape)
    return tasks


class Stream:
    """Keep the original protocol; establish legacy alignment across 3 sync bytes."""
    def __init__(self, crc):
        self.crc = crc
        self.decoder = Decoder() if crc else None
        self.buf = bytearray()
        self.locked = False
        self.resyncs = 0
        self.last_seq = None

    def counters(self):
        if self.crc:
            d = self.decoder
            return dict(crc_errors=d.crc_errors, missing=d.missing,
                        duplicates=d.duplicates, resets=d.resets,
                        discarded_bytes=d.discarded_bytes)
        return dict(resyncs=self.resyncs)

    def feed(self, chunk):
        if self.crc:
            for f in self.decoder.feed(chunk):
                if not f.reset:
                    self.last_seq = f.sequence
                    yield f.values
            return
        self.buf.extend(chunk)
        n = LEGACY_PACKET_SIZE
        while len(self.buf) >= n + 1:
            if not self.locked:
                if len(self.buf) < 2*n + 1:
                    break
                j = next((i for i in range(len(self.buf)-2*n)
                          if self.buf[i] == self.buf[i+n] == self.buf[i+2*n] == 0xA5), None)
                if j is None:
                    del self.buf[:-2*n]
                    break
                del self.buf[:j]
                self.locked = True
            if len(self.buf) < n+1:
                break
            if self.buf[0] != 0xA5 or self.buf[n] != 0xA5:
                self.locked = False
                self.resyncs += 1
                del self.buf[0]
                continue
            values = LEGACY_PAYLOAD.unpack_from(self.buf, 1)
            del self.buf[:n]
            yield values


def read_batch(port, stream, deadline):
    remaining = max(0.0, deadline - time.monotonic())
    if not select.select([port], [], [], min(.1, remaining))[0]:
        return time.monotonic(), []
    chunk = port.read(min(port.in_waiting or 1, 65536))
    stamp = time.monotonic()
    return stamp, list(stream.feed(chunk))


def collect(port, task, args):
    port.reset_input_buffer()
    stream = Stream(args.crc)
    print("Prepare: 3 seconds. Keep the IMU in the starting pose.", flush=True)
    ready = time.monotonic() + 3
    warm_count = 0
    while time.monotonic() < ready:
        _, values = read_batch(port, stream, ready)
        warm_count += len(values)
    if warm_count < args.expected_rate * 1.5:
        raise ValueError(f"Only {warm_count} samples during preparation. "
                         "Check firmware, serial settings and IMU streaming.")
    start_counters = stream.counters()
    previous_seq = stream.last_seq
    rows, cues = [], []
    start = time.monotonic()
    total = sum(p["seconds"] for p in task["phases"])
    deadline = start + total
    next_cue = start
    for p in task["phases"]:
        now = time.monotonic()
        cues.append(dict(p, cue_time_s=now-start, planned_time_s=next_cue-start))
        print(f"\a[{next_cue-start:5.1f}/{total:g} s] {p['cue']}", flush=True)
        next_cue += p["seconds"]
        while time.monotonic() < next_cue:
            stamp, values = read_batch(port, stream, next_cue)
            elapsed = stamp-start
            if 0 <= elapsed < total:
                rows.extend((round(elapsed, 6), *v) for v in values)
    print("\aRecording complete.", flush=True)
    end_counters = stream.counters()
    errors = {k: end_counters[k]-v for k, v in start_counters.items()}
    for i, p in enumerate(cues):
        p["end_time_s"] = cues[i+1]["cue_time_s"] if i+1 < len(cues) else total
    return rows, cues, errors, previous_seq, stream.last_seq


def quality(rows, cues, errors, task, args):
    issues, warnings = [], []
    if len(rows) < 3:
        return {}, ["No usable samples."], []
    a = np.asarray(rows, dtype=float)
    t, x = a[:, 0], a[:, 1:]
    # Last row of each USB batch, robust long-baseline slopes.
    idx = np.flatnonzero(np.r_[np.diff(t)>0, True])
    rate = float("nan")
    if len(idx) >= 8 and t[-1]-t[0] > 1:
        idx = idx[np.linspace(0, len(idx)-1, min(24,len(idx)), dtype=int)]
        di = idx[None,:]-idx[:,None]
        dt = t[idx][None,:]-t[idx][:,None]
        use = dt >= (t[idx[-1]]-t[idx[0]])/2
        if np.any(use):
            rate = float(np.median(di[use]/dt[use]))
    total = sum(p["seconds"] for p in task["phases"])
    count_rate = len(rows)/total
    near_rail = float(np.mean(np.abs(x)>=32700))
    repeated = float(np.mean(np.all(np.diff(x,axis=0)==0,axis=1)))
    if not np.isfinite(rate) or abs(rate/args.expected_rate-1)>.10:
        issues.append(f"Unexpected effective rate {rate:.1f} Hz (expected {args.expected_rate:g}).")
    if abs(count_rate/args.expected_rate-1)>.10:
        issues.append(f"Sample count rate {count_rate:.1f} Hz is inconsistent.")
    if any(errors.values()):
        issues.append(f"Stream framing/continuity faults: {errors}")
    if near_rail > .001:
        issues.append("More than 0.1% of axis values are near saturation.")
    if repeated > .10 and not args.crc:
        issues.append("More than 10% identical adjacent six-axis rows.")
    stats = dict(samples=len(rows), host_rate_hz=rate if np.isfinite(rate) else None,
                 count_rate_hz=count_rate, near_rail_fraction=near_rail,
                 repeated_fraction=repeated, host_batch_max_gap_s=float(np.max(np.diff(t))),
                 stream_errors=errors, sequence_verified=args.crc and not any(errors.values()),
                 mean_raw=x.mean(0).tolist(), std_raw=x.std(0).tolist())
    for p in cues:
        lo, hi = np.searchsorted(t, [p["cue_time_s"], p["end_time_s"]])
        p.update(first_row=int(lo), end_row_exclusive=int(hi))
    if task["stage"] in ("pose", "table"):
        # Ignore the first/last second when checking static measurements.
        z=x[(t>=1)&(t<=total-1)]
        if len(z)<3:
            issues.append("Insufficient settled data.")
        else:
            acc=z[:,:3]*G_PER_COUNT
            gyro=z[:,3:]*DPS_PER_COUNT
            mean=acc.mean(0); magnitude=float(np.linalg.norm(mean))
            accel_variation=float(np.sqrt(np.mean(np.sum((acc-mean)**2,axis=1))))
            gyro_variation=float(np.sqrt(np.mean(np.sum((gyro-gyro.mean(0))**2,axis=1))))
            stats.update(settled_mean_accel_g=mean.tolist(), settled_gravity_norm_g=magnitude,
                         settled_accel_variation_g=accel_variation,
                         settled_gyro_variation_dps=gyro_variation)
            if not .8<=magnitude<=1.2:
                issues.append("Stationary acceleration magnitude is far from 1g; check range.")
            if accel_variation>.035 or gyro_variation>3:
                warnings.append("Static recording has noticeable variation; check support/vibration.")
            if task["stage"]=="pose":
                i="xyz".index(task["axis"])
                if task["sign"]*mean[i]<.85 or np.linalg.norm(np.delete(mean,i))>.25:
                    issues.append("Measured gravity does not match the requested axis/sign. "
                                  "Check the sensor axis markings.")
                elif np.linalg.norm(np.delete(mean,i))>.06:
                    warnings.append("Pose may be tilted; improve alignment for accurate scale calibration.")
    return stats, issues, warnings


def write_json(path, obj):
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    tmp.replace(path)


def save_attempt(session, task, rows, cues, stats, errors, issues, warnings, status, seq, args):
    folder=session/task["stage"]/task["id"]
    folder.mkdir(parents=True, exist_ok=True)
    stamp=datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    csv_path=folder/f"{task['id']}_{stamp}.csv"
    tmp=csv_path.with_suffix(".csv.tmp")
    with tmp.open("x",newline="",encoding="utf-8") as f:
        writer=csv.writer(f)
        writer.writerow(CSV_COLUMNS)
        writer.writerows(rows)
    tmp.replace(csv_path)
    write_json(csv_path.with_suffix(".json"), dict(
        task=task, status=status, recorded_at=datetime.now().isoformat(),
        csv=csv_path.name, quality=stats, issues=issues, warnings=warnings, phases=cues,
        sequence_before_capture=seq[0], sequence_last=seq[1], stream_errors=errors,
        protocol="crc" if args.crc else "legacy", baud=args.baud,
        timestamp="Host monotonic batch arrival, relative seconds; not hardware sample time",
        phase_rows="Zero-based, end exclusive; approximate host-cue alignment",
        units="Raw signed int16 counts", nominal_odr_hz=833,
        expected_effective_rate_hz=args.expected_rate,
        accel_g_per_count=G_PER_COUNT, gyro_dps_per_count=DPS_PER_COUNT))
    print(f"Saved {status}: {csv_path}",flush=True)


def completed(session):
    accepted=set()
    for path in session.glob("*/*/*.json"):
        try:
            meta=json.loads(path.read_text())
            if meta["status"]=="accepted" and (path.parent/meta["csv"]).is_file():
                accepted.add(meta["task"]["id"])
        except (OSError,ValueError,KeyError):
            print(f"Warning: unreadable metadata {path}",file=sys.stderr)
    return accepted


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port",default="/dev/ttyUSB1")
    protocol=parser.add_mutually_exclusive_group()
    protocol.add_argument("--crc",dest="crc",action="store_true",help="19-byte CRC firmware (default)")
    protocol.add_argument("--legacy",dest="crc",action="store_false",help="13-byte legacy firmware")
    parser.set_defaults(crc=True)
    parser.add_argument("--baud",type=int)
    parser.add_argument("--expected-rate",type=float,default=783)
    parser.add_argument("--output",type=Path,default=ROOT)
    parser.add_argument("--resume",type=Path,help="Existing session directory; continue unfinished tasks")
    parser.add_argument("--stages",nargs="+",choices=STAGES,default=list(STAGES))
    parser.add_argument("--pose-reps",type=int,default=3)
    parser.add_argument("--table-reps",type=int,default=3)
    parser.add_argument("--hand-reps",type=int,default=5)
    parser.add_argument("--rotation-reps",type=int,default=2)
    parser.add_argument("--gesture-reps",type=int,default=3,help="Continuous blocks per shape")
    parser.add_argument("--gestures-per-block",type=int,default=3)
    parser.add_argument("--list",action="store_true",help="Print the plan without opening UART")
    args=parser.parse_args()
    if args.baud is None:
        args.baud=DEFAULT_BAUD if args.crc else LEGACY_BAUD
    if args.baud<=0 or not np.isfinite(args.expected_rate) or args.expected_rate<=0:
        parser.error("Baud and expected rate must be positive.")
    if min(args.pose_reps,args.table_reps,args.hand_reps,args.rotation_reps,args.gesture_reps)<0 or args.gestures_per_block<1:
        parser.error("Repetitions must be nonnegative and gestures per block positive.")
    if args.resume:
        session=args.resume.resolve()
        manifest=json.loads((session/"session.json").read_text())
        tasks=manifest["tasks"]
        if (args.crc,args.baud,args.expected_rate)!=(manifest["crc"],manifest["baud"],manifest["expected_rate"]):
            parser.error("Resume with the original protocol, baud and expected rate.")
        done=completed(session)
    else:
        tasks=plan(args)
        session=args.output.resolve()/datetime.now().strftime("session_%Y%m%d_%H%M%S_%f")
        done=set()
    pending=[t for t in tasks if t["id"] not in done]
    print(f"Calibration: {len(tasks)} tasks, {len(done)} complete; "
          f"{sum(sum(p['seconds'] for p in t['phases']) for t in pending)/60:.1f} min remaining recording time.")
    print("Raw CSVs unchanged in format; separate metadata records poses, cue times and quality.")
    if args.list:
        for t in pending:
            print(t["id"],sum(p["seconds"] for p in t["phases"]),"s |",t["setup"])
        return 0
    if not pending:
        print("No unfinished tasks.")
        return 0
    import serial
    if not args.resume:
        session.mkdir(parents=True,exist_ok=False)
        write_json(session/"session.json",dict(version=1,created_at=datetime.now().isoformat(),
                   crc=args.crc,baud=args.baud,expected_rate=args.expected_rate,tasks=tasks))
    print(f"Session: {session}\nResume: python3 PCFiles/CalibrationRecorder.py --resume {shlex.quote(str(session))}"
          + (" --crc" if args.crc else " --legacy")+f" --port {shlex.quote(args.port)} --baud {args.baud} --expected-rate {args.expected_rate:g}")
    for task in pending:
        while True:
            print(f"\n[{len(done)+1}/{len(tasks)}] {task['id']} | {task['setup']}")
            cmd=input("Enter = record, s = skip for now, q = quit: ").strip().lower()
            if cmd=="q": return 0
            if cmd=="s": break
            if cmd: continue
            try:
                # Open a fresh UART connection on every attempt. A USB
                # disconnect invalidates only this attempt, not the session.
                with open_serial(serial,args) as port:
                    rows,cues,errors,seq0,seq1=collect(port,task,args)
            except OSError as exc:
                print(f"UART interrupted: {exc}. Incomplete capture discarded.")
                print("Check USB and FPGA streaming, then press Enter to retry.")
                continue
            except ValueError as exc:
                print(exc); continue
            stats,issues,warnings=quality(rows,cues,errors,task,args)
            rate=stats.get("host_rate_hz")
            print(f"{len(rows)} samples | effective host rate {rate if rate is not None else 'unknown'} Hz")
            for msg in issues: print("FAIL:",msg)
            for msg in warnings: print("CHECK:",msg)
            if issues:
                status="rejected"
            else:
                default="r" if warnings else "a"
                answer=input(f"Accept (a), repeat (r), quit (q) [{default}]: ").strip().lower() or default
                while answer not in ("a","r","q"):
                    answer=input("Enter a, r or q: ").strip().lower()
                status="accepted" if answer=="a" else "rejected"
            save_attempt(session,task,rows,cues,stats,errors,issues,warnings,status,(seq0,seq1),args)
            if issues:
                print("Rejected capture retained for diagnosis. Please repeat.")
                continue
            if answer=="q": return 0
            if status=="accepted":
                done.add(task["id"]); break
    print(f"Completed {len(done)}/{len(tasks)} tasks. Resume the session for any skipped tasks.")
    return 0


if __name__=="__main__":
    try:
        sys.exit(main())
    except (KeyboardInterrupt,EOFError):
        print("\nStopped. Completed captures are retained; resume the same session.")
    except (OSError,ValueError) as exc:
        print(f"Calibration error: {exc}",file=sys.stderr)
        sys.exit(1)
