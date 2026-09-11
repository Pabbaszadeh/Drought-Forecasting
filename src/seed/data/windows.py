"""Endpoint windows and raw missing-input masks."""

import numpy as np


def antecedent_indices(days, target_day, input_days, lead_days):
    """Select historical records using the no-leap model index."""
    days = np.asarray(days).astype("datetime64[D]")
    if days.ndim != 1 or np.any(np.diff(days).astype(int) <= 0):
        raise ValueError("dates must be unique and increasing")
    if input_days < 1 or lead_days < 1:
        raise ValueError("input length and lead must be positive")
    matches = np.flatnonzero(days == np.datetime64(target_day))
    if len(matches) != 1:
        raise ValueError("target date must occur once in the aligned archive")
    end = int(matches[0]) - lead_days
    start = end - input_days + 1
    if start < 0:
        raise ValueError("insufficient antecedent history")
    return start, end


def unpack_missing(packed, flat_size, grid_shape, bitorder="little"):
    """Decode each packed day separately."""
    if int(flat_size) != int(np.prod(grid_shape)):
        raise ValueError("mask width differs from model grid")
    packed = np.asarray(packed, dtype=np.uint8)
    unpacked = np.unpackbits(packed, axis=-1, count=int(flat_size), bitorder=bitorder)
    return unpacked.reshape((*packed.shape[:-1], *grid_shape)).astype(bool)
