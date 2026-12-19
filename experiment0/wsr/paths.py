"""Layout of the working directory (all outputs of the pipeline). Set it with --work or the env var EXP0_WORK."""
import argparse, os

DEFAULT = os.environ.get("EXP0_WORK", "exp0_work")


def add_work_arg(ap: argparse.ArgumentParser):
    ap.add_argument("--work", default=DEFAULT, help="working directory for all outputs (default: $EXP0_WORK or ./exp0_work)")


class Paths:
    def __init__(self, root):
        self.root = os.path.abspath(root)
        j = lambda *p: os.path.join(self.root, *p)
        self.thresholds = j("thresholds.json")
        self.calibration = j("calibration")
        self.runs = j("runs")
        self.selection = j("selection")
        self.reading = j("reading")
        self.control = j("control")
        self.judge = j("judge")
        self.report = j("report")

    def run_dir(self, name, seed):
        return os.path.join(self.runs, name, f"seed{seed}")

    def decisive(self, game):
        return os.path.join(self.calibration, f"decisive_{game}.npz")
