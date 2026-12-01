"""Explicit per-finger geometry for custom native netlists and data headers."""

import math


def finger_count(nf):
    if (
        isinstance(nf, bool)
        or not isinstance(nf, (float, int))
        or not math.isfinite(nf)
        or nf <= 0
        or int(nf) != nf
    ):
        raise ValueError("nf must be a finite positive integer")
    return int(nf)


def nf_assignment(nf, *, separator=" "):
    count = finger_count(nf)
    # Preserve the verified NF=1 header/netlist exactly. Some native fillers
    # generated zero CV values when an unnecessary nf=1 header was added.
    return f"{separator}nf={count}" if count != 1 else ""
