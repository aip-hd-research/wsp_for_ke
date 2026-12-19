"""Editing methods by name; hyperparameter overrides are keyword arguments."""
from . import and_reader, baselines, writer

METHODS = {
    "Writer": writer.Writer,
    "WriterD": lambda m, t, **kw: writer.Writer(m, t, disjoint=True, **kw),
    "WriterAND": and_reader.WriterAND,
    "ROME": baselines.ROME, "ROME-period": baselines.ROMEPeriod, "MEMIT": baselines.MEMIT, "AlphaEdit": baselines.AlphaEdit,
    "ROME-LTI": baselines.ROMELTI, "ROME-LTI-fix": baselines.ROMELTIfix, "RETS": baselines.RETS,
}


def get_method(name, model, tok, hp=None):
    return METHODS[name](model, tok, **(hp or {}))
