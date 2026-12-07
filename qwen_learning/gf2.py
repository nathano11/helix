"""Ordered left-nullspace basis of binary relation matrices."""

import numpy as np


def dependency_masks(rows, tick=None):
    """Yield independent relation selectors as integers, lowest bit = first row.

    Reduce each input against earlier independent rows. The row and its
    selector are both packed integers, so each XOR updates every machine
    limb in C. A dependent row gives the unique combination of earlier pivot
    rows and itself. First-row pivot preference reproduces the frozen MPQS
    basis order while letting consumers stop after their first useful vector.
    """
    width = len(rows[0]) if len(rows) else 0
    pivots = [None] * width
    for index, row in enumerate(rows):
        if tick is not None:
            tick()
        if len(row) != width:
            raise ValueError("GF(2) rows must have equal width")
        # Relation constructors supply 0/1 integers. bytes(list) is a
        # single C pass; packbits folds eight columns into each byte.
        bits = (np.frombuffer(bytes(row), dtype=np.uint8)
                if isinstance(row, (list, tuple)) else row)
        value = int.from_bytes(np.packbits(bits, bitorder="little"), "little")
        selector = 1 << index
        while value:
            leading = value.bit_length() - 1
            pivot = pivots[leading]
            if pivot is None:
                pivots[leading] = (value, selector)
                break
            value ^= pivot[0]
            selector ^= pivot[1]
        else:
            yield selector


def selected_indices(mask):
    """Visit each set bit once, in input row order."""
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit
