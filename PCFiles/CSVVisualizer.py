#!/usr/bin/env python3
"""Browse IMU captures, sensor channels, and estimated 2D trajectories."""

import argparse
import csv
import math
from tkinter import Button, Frame, Label, Tk

import numpy as np
from matplotlib import rc_context
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from DataRecorder import CAPTURE_SECONDS, CSV_COLUMNS, DATA_DIR, SHAPES
from DataVisualizer import ACCEL_MPS2_PER_LSB, GYRO_DPS_PER_LSB


SHAPE_KEYS = {key.decode(): shape for key, shape in SHAPES.items()}
PAGE = "#eef2f7"
PANEL = "#ffffff"
INK = "#17263c"
MUTED = "#53657d"
LINE = "#dae3ee"
ACCENT = "#2458c5"
HOVER = "#e4edfc"
TRACE_COLORS = ("#2458c5", "#a84b11", "#087d69")
FONT = "DejaVu Sans"
REST_SECONDS = 0.15


def read_capture(path, *, include_quality=False):
    times = []
    channels = [[] for _ in CSV_COLUMNS[1:]]
    previous = None
    faults = 0

    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not set(CSV_COLUMNS).issubset(reader.fieldnames or ()):
            raise ValueError("Missing IMU CSV columns.")
        has_sequence = "sequence" in (reader.fieldnames or ())

        for row in reader:
            try:
                timestamp = float(row["time_s"])
                values = [int(row[name]) for name in CSV_COLUMNS[1:]]
                if has_sequence:
                    sequence = int(row["sequence"])
                    if not 0 <= sequence <= 0xFFFFFFFF:
                        raise ValueError("Invalid uint32 sequence.")
                    if previous is not None:
                        faults += ((sequence - previous) & 0xFFFFFFFF) != 1
                    previous = sequence
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid IMU sample on line {reader.line_num}.") from exc
            if not math.isfinite(timestamp):
                raise ValueError(f"Invalid timestamp on line {reader.line_num}.")

            times.append(timestamp)
            for channel, value in zip(channels, values):
                channel.append(value)

    if not times:
        raise ValueError("This CSV contains no samples.")
    if include_quality:
        return times, channels, faults if has_sequence else None
    return times, channels


def integrate_samples(values, step_seconds):
    averages = (values[:-1] + values[1:]) / 2
    return np.vstack((np.zeros((1, values.shape[1])), np.cumsum(averages * step_seconds, axis=0)))


def estimate_path(times, channels):
    """Estimate displacement in metres in the best-fit plane of the motion."""
    if len(times) < 3 or times[-1] <= times[0]:
        return None

    # UART reads batch packets. Use the observed span to space samples uniformly.
    step_seconds = (times[-1] - times[0]) / (len(times) - 1)
    rest_samples = max(1, min(len(times) // 4, round(REST_SECONDS / step_seconds)))
    acceleration = np.array(channels[:3], dtype=float).T * ACCEL_MPS2_PER_LSB
    gyro = np.deg2rad(np.array(channels[3:], dtype=float).T * GYRO_DPS_PER_LSB)
    gravity = np.median(acceleration[:rest_samples], axis=0)
    gyro -= np.median(gyro[:rest_samples], axis=0)

    # Track rotation from the current sensor frame into the initial sensor frame.
    identity = np.eye(3)
    orientation = identity
    angular_steps = (gyro[:-1] + gyro[1:]) * (step_seconds / 2)
    for index, delta in enumerate(angular_steps, start=1):
        angle = math.hypot(*delta)
        if angle:
            x, y, z = delta / angle
            cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
            rotation = identity + math.sin(angle) * cross + (1 - math.cos(angle)) * (cross @ cross)
            orientation = orientation @ rotation
        acceleration[index] = orientation @ acceleration[index]

    velocity = integrate_samples(acceleration - gravity, step_seconds)
    position = integrate_samples(velocity, step_seconds)
    centered = position - position.mean(axis=0)
    _, _, directions = np.linalg.svd(centered, full_matrices=False)
    plane = directions[:2]
    dominant = np.argmax(np.abs(plane), axis=1)
    plane *= np.sign(plane[np.arange(2), dominant])[:, None]
    return position @ plane.T


class CaptureViewer:
    def __init__(self, root, raw):
        self.root = root
        self.raw = raw
        self.shape = None
        self.index = 0
        self.capture = None
        self.show_time = False

        root.title("IMU Capture Viewer")
        root.geometry("1240x790")
        root.minsize(800, 600)
        root.configure(background=PAGE)
        root.bind("<KeyPress>", self._on_key)

        header = Frame(root, background=PAGE)
        header.pack(fill="x", padx=24, pady=(18, 12))
        Label(header, text="IMU Capture Viewer", bg=PAGE, fg=INK,
              font=(FONT, 21, "bold")).pack(side="left")
        self._button(header, "Q  Quit", root.destroy).pack(side="right")

        controls = Frame(root, background=PAGE)
        controls.pack(fill="x", padx=24, pady=(0, 12))
        self.shape_buttons = {}
        for key, shape in SHAPE_KEYS.items():
            button = self._button(controls, f"{key}  {shape.title()}",
                                  lambda selected=shape: self._select_shape(selected))
            button.pack(side="left", padx=(0, 5))
            self.shape_buttons[shape] = button

        time_controls = Frame(controls, background=PAGE)
        time_controls.pack(side="right")
        Label(time_controls, text="X-axis", bg=PAGE, fg=MUTED,
              font=(FONT, 9)).pack(side="left", padx=(0, 8))
        self.axis_buttons = {}
        for show_time, name in ((False, "Sample order"), (True, "Receive time")):
            button = self._button(time_controls, name,
                                  lambda selected=show_time: self._select_time_axis(selected))
            button.pack(side="left", padx=(0, 2))
            self.axis_buttons[show_time] = button

        file_bar = Frame(root, bg=PANEL, highlightthickness=1, highlightbackground=LINE)
        file_bar.pack(fill="x", padx=24, pady=(0, 12))
        details = Frame(file_bar, background=PANEL)
        details.pack(side="left", fill="x", padx=14, pady=10)
        self.filename = Label(details, bg=PANEL, fg=INK, font=(FONT, 12, "bold"))
        self.filename.pack(anchor="w")
        self.file_info = Label(details, bg=PANEL, fg=MUTED, font=(FONT, 9))
        self.file_info.pack(anchor="w", pady=(2, 0))
        self.next_button = self._button(file_bar, "Next ›  D", lambda: self._move(1))
        self.next_button.pack(side="right", padx=(5, 12), pady=8)
        self.previous_button = self._button(file_bar, "A  ‹ Previous", lambda: self._move(-1))
        self.previous_button.pack(side="right", pady=8)

        charts = Frame(root, bg=PAGE)
        charts.pack(fill="both", expand=True, padx=24, pady=(0, 18))
        charts.columnconfigure(0, weight=3, uniform="charts")
        charts.columnconfigure(1, weight=2, uniform="charts")
        charts.rowconfigure(0, weight=1)

        chart = Frame(charts, bg=PANEL, highlightthickness=1, highlightbackground=LINE)
        chart.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        self.figure = Figure(figsize=(7, 5), dpi=96, facecolor=PANEL, layout="constrained")
        self.gyro_ax, self.acc_ax = self.figure.subplots(2, sharex=True)
        self.gyro_lines = self._setup_plot(self.gyro_ax, "Angular velocity", "deg/s", "G")
        self.acc_lines = self._setup_plot(self.acc_ax, "Acceleration", "m/s²", "A")
        self.message = self.figure.text(0.5, 0.53, "", ha="center", va="center",
                                        color=MUTED, fontsize=12, wrap=True)
        self.canvas = FigureCanvasTkAgg(self.figure, master=chart)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=14, pady=8)

        path_chart = Frame(charts, bg=PANEL, highlightthickness=1, highlightbackground=LINE)
        path_chart.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        self._setup_trajectory(path_chart)

        self._select_time_axis(False)
        self._select_shape(SHAPE_KEYS["1"])

    @staticmethod
    def _button(parent, text, action):
        return Button(parent, text=text, command=action, bg=PANEL, fg=INK,
                      activebackground=HOVER, activeforeground=INK, disabledforeground="#8795a7",
                      font=(FONT, 10), relief="flat", bd=0, padx=10, pady=6,
                      highlightthickness=1, highlightbackground=LINE, highlightcolor=ACCENT)

    @staticmethod
    def _select_button(buttons, selected):
        for value, button in buttons.items():
            is_selected = value == selected
            button.configure(bg=ACCENT if is_selected else PANEL,
                             fg=PANEL if is_selected else INK,
                             activebackground=ACCENT if is_selected else HOVER,
                             activeforeground=PANEL if is_selected else INK,
                             highlightbackground=ACCENT if is_selected else LINE)

    def _setup_plot(self, axis, title, unit, prefix):
        self._style_axis(axis)
        axis.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold", pad=9)
        axis.set_ylabel("Raw counts" if self.raw else unit, color=MUTED)
        axis.margins(y=0.10)

        lines = [axis.plot([], [], color=color, label=f"{prefix}{name}", linewidth=1.15)[0]
                 for name, color in zip("XYZ", TRACE_COLORS)]
        axis.legend(loc="lower right", bbox_to_anchor=(1, 1.02), ncol=3,
                    frameon=False, borderaxespad=0, fontsize=9, labelcolor=MUTED,
                    handlelength=1.5, columnspacing=1.2)
        return lines

    @staticmethod
    def _style_axis(axis):
        axis.tick_params(color=LINE, labelcolor=MUTED, labelsize=9)
        axis.set_axisbelow(True)
        axis.grid(color="#e6edf5", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["bottom", "left"]].set_color(LINE)

    def _setup_trajectory(self, parent):
        Label(parent, text="Estimated 2D trajectory", bg=PANEL, fg=INK,
              font=(FONT, 12, "bold")).pack(anchor="w", padx=16, pady=(13, 2))
        Label(parent, text="Best-fit motion plane", bg=PANEL, fg=MUTED,
              font=(FONT, 9)).pack(anchor="w", padx=16)
        Label(parent, text="Assumes a still start. The path can drift.", bg=PANEL, fg=MUTED,
              font=(FONT, 9)).pack(side="bottom", anchor="w", padx=16, pady=(2, 12))

        figure = Figure(figsize=(4.5, 4), dpi=96, facecolor=PANEL, layout="constrained")
        self.path_ax = figure.subplots()
        self._style_axis(self.path_ax)
        self.path_ax.set_aspect("equal", adjustable="box")
        self.path_ax.set_xlabel("Plane X (cm)", color=MUTED)
        self.path_ax.set_ylabel("Plane Y (cm)", color=MUTED)
        self.path_line, = self.path_ax.plot([], [], color=ACCENT, linewidth=1.7)
        self.path_start, = self.path_ax.plot([], [], "o", label="Start", markersize=8,
                                            mfc=PANEL, mec=TRACE_COLORS[2], mew=1.8)
        self.path_end, = self.path_ax.plot([], [], "o", label="End", markersize=5,
                                          color=TRACE_COLORS[1])
        self.path_ax.legend(loc="lower right", bbox_to_anchor=(1, 1.02), ncol=2,
                            frameon=False, borderaxespad=0, fontsize=9, labelcolor=MUTED)
        self.path_message = figure.text(0.5, 0.5, "", ha="center", va="center",
                                        color=MUTED, fontsize=11, wrap=True)
        self.path_canvas = FigureCanvasTkAgg(figure, master=parent)
        self.path_canvas.get_tk_widget().pack(fill="both", expand=True, padx=14, pady=6)

    def _on_key(self, event):
        key = event.char.lower()
        if key in SHAPE_KEYS:
            self._select_shape(SHAPE_KEYS[key])
        elif key == "a":
            self._move(-1)
        elif key == "d":
            self._move(1)
        elif key == "q":
            self.root.destroy()

    def _select_shape(self, shape):
        if shape != self.shape:
            self.index = 0
        self.shape = shape
        self.files = sorted(path for path in (DATA_DIR / shape).glob("*.csv") if path.is_file())
        self.index = min(self.index, max(0, len(self.files) - 1))
        self._select_button(self.shape_buttons, shape)
        self._load_file()

    def _move(self, offset):
        index = self.index + offset
        if 0 <= index < len(self.files):
            self.index = index
            self._load_file()

    def _select_time_axis(self, show_time):
        self.show_time = show_time
        self._select_button(self.axis_buttons, show_time)
        if self.capture is not None:
            self._draw_capture()

    def _load_file(self):
        for button, available in ((self.previous_button, self.index > 0),
                                  (self.next_button, self.index + 1 < len(self.files))):
            button.configure(state="normal" if available else "disabled")
        self.capture = None
        if not self.files:
            self.filename.configure(text=f"{self.shape.title()} captures")
            self.file_info.configure(text="0 captures")
            self._show_message(f"No CSV captures in Data/{self.shape}/")
            self._draw_trajectory(None, "Select a recorded capture.")
            return

        path = self.files[self.index]
        self.filename.configure(text=path.name)
        position = f"Capture {self.index + 1} of {len(self.files)}"
        try:
            times, channels, faults = read_capture(path, include_quality=True)
            self.capture = (times, channels)
        except (OSError, ValueError, csv.Error) as exc:
            self.file_info.configure(text=position)
            self._show_message(f"Could not read the capture.\n{exc}")
            self._draw_trajectory(None, "The capture could not be read.")
            return

        quality = "sequence unverified" if faults is None else f"{faults} sequence faults"
        self.file_info.configure(text=f"{position}   ·   {len(times):,} samples   ·   {quality}")
        self._draw_capture()
        if faults:
            self._draw_trajectory(None, "Sequence gaps: trajectory disabled for this capture.")
        else:
            self._draw_trajectory(estimate_path(times, channels))

    def _draw_trajectory(self, path, empty_message="More timed samples are needed."):
        self.path_ax.set_visible(path is not None)
        self.path_message.set_visible(path is None)
        if path is None:
            self.path_message.set_text(empty_message)
        else:
            x, y = path.T * 100
            self.path_line.set_data(x, y)
            self.path_start.set_data(x[:1], y[:1])
            self.path_end.set_data(x[-1:], y[-1:])
            half_span = max(1, 0.6 * max(np.ptp(x), np.ptp(y)))
            for values, set_limits in ((x, self.path_ax.set_xlim), (y, self.path_ax.set_ylim)):
                center = (values.max() + values.min()) / 2
                set_limits(center - half_span, center + half_span)
        self.path_canvas.draw_idle()

    def _show_message(self, text):
        for axis in (self.gyro_ax, self.acc_ax):
            axis.set_visible(False)
        self.message.set_text(text)
        self.message.set_visible(True)
        self.canvas.draw_idle()

    def _draw_capture(self):
        times, channels = self.capture
        self.message.set_visible(False)
        if self.show_time:
            x = times
            self.acc_ax.set_xlim(min(0, min(times)), max(CAPTURE_SECONDS, max(times)))
            self.acc_ax.set_xlabel("Receive time (s)", color=MUTED)
        else:
            x = range(1, len(times) + 1)
            self.acc_ax.set_xlim(0, len(times) + 1)
            self.acc_ax.set_xlabel("Sample index", color=MUTED)

        for axis, lines, values, scale in (
            (self.gyro_ax, self.gyro_lines, channels[3:], GYRO_DPS_PER_LSB),
            (self.acc_ax, self.acc_lines, channels[:3], ACCEL_MPS2_PER_LSB),
        ):
            axis.set_visible(True)
            for line, channel in zip(lines, values):
                y = channel if self.raw else np.asarray(channel) * scale
                line.set_data(x, y)
                line.set_marker("o" if len(times) == 1 else "None")
            axis.relim()
            axis.autoscale_view(scalex=False)
        self.canvas.draw_idle()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", action="store_true", help="Plot raw signed integer readings")
    args = parser.parse_args()

    root = Tk()
    with rc_context({"path.simplify": False}):
        CaptureViewer(root, args.raw)
        root.mainloop()


if __name__ == "__main__":
    main()
