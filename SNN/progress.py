"""Live terminal progress for architecture sweeps."""
import os
import shutil
import sys


def bar(count, total, width=24):
    filled = min(width, width * count // max(total, 1))
    return f"[{'=' * filled}{'.' * (width - filled)}]"


class SweepProgress:
    def __init__(self, total, epochs, leaders):
        self.enabled = sys.stdout.isatty() and os.environ.get("TERM") != "dumb"
        self.total = total
        self.epochs = epochs
        self.leaders = leaders
        self.lines = 0
        self.completed = 0
        self.epoch = 0
        self.detail = ""
        self.status = ""

    def start(self, completed, status):
        self.completed, self.status = completed, status
        self.epoch, self.detail = 0, ""
        self.render()

    def record_epoch(self, row):
        self.epoch = row["epoch"]
        metrics = row["validation"]
        self.detail = (f"  {row['seconds']:.1f} s  "
                       f"F1 mean {metrics['macro_f1']:.3f}  worst {metrics['worst_macro_f1']:.3f}")
        self.render()

    def finish(self, completed, status, leaders):
        self.completed, self.status, self.leaders = completed, status, leaders
        self.render()

    def render(self):
        if not self.enabled:
            return
        lines = [
            f"Sweep  {bar(self.completed, self.total)}  {self.completed}/{self.total} trials finished",
            self.status,
            f"Epoch  {bar(self.epoch, self.epochs)}  {self.epoch}/{self.epochs}{self.detail}",
            "",
            "Top 5    Mean F1  Worst    Trial / settings",
        ]
        for i, row in enumerate(self.leaders[:5], 1):
            config, val = row["config"], row["validation"]
            layers = " > ".join("Conv" if layer == "conv" else "PW" for layer in config.get("layer_types", []))
            label = f"{config['variant']} {layers}" if layers else config["family"]
            lines.append(f"{i:>3}      {val['macro_f1']:>7.3f}  {val['worst_macro_f1']:>5.3f}    "
                         f"{row['id']}  {label} {config['widths']}  {config['steps_per_sample']} steps/sample  "
                         f"scale {config['rate_scale']}  tau {config['tau_ms']} ms")
        lines.extend([""] * (10 - len(lines)))
        width = max(1, shutil.get_terminal_size().columns - 1)
        if self.lines:
            sys.stdout.write(f"\x1b[{self.lines}F")
        sys.stdout.write("".join(f"\x1b[2K{line[:width]}\n" for line in lines))
        sys.stdout.flush()
        self.lines = len(lines)
