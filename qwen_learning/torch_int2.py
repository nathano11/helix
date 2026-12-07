"""Decode four learner-weight codes per byte with a 256-row lookup on torch devices."""
from functools import lru_cache
import statistics
import time


@lru_cache(maxsize=8)
def _byte_codes(device):
    import torch

    byte_values = torch.arange(256, device=device)
    shifts = torch.arange(0, 8, 2, device=device)
    return (byte_values[:, None] >> shifts) & 3


def decode_int2(packed, levels, count):
    """Decode the last axis of uint8 rows, respecting per-row trailing padding.

    The four levels share one codebook across the rows. Index once per byte,
    using the same byte-table technique as the Homonculus M4RI kernel.
    """
    import torch

    if packed.ndim == 0 or packed.dtype != torch.uint8:
        raise ValueError("packed must have a byte axis and dtype torch.uint8")
    if type(count) is not int or count < 0 or packed.size(-1) != (count + 3) // 4:
        raise ValueError("packed byte width does not match the code count")
    if levels.shape != (4,) or levels.device != packed.device:
        raise ValueError("four codebook entries are required on the packed tensor's device")
    table = levels[_byte_codes(packed.device)]
    values = table.index_select(0, packed.reshape(-1).int())
    return values.reshape(*packed.shape[:-1], packed.size(-1) * 4)[..., :count]


def benchmark_int2(device="cuda", repeats=5):
    """Measure decode on device-resident inputs, including the codebook table build."""
    import torch

    if device not in ("cpu", "cuda") or repeats < 1:
        raise ValueError("select cpu or cuda and at least one repetition")
    if device == "cuda" and not torch.cuda.is_available():
        return {"ok": False, "reason": "CUDA unavailable", "device": device}
    rows, width = 64, 4095
    packed = torch.arange(rows * ((width + 3) // 4), device=device).byte().reshape(rows, -1)
    levels = torch.tensor([-1.75, -0.25, 0.125, 2.0], dtype=torch.float64, device=device)
    shifts = torch.arange(0, 8, 2, device=device)

    def reference():
        codes = (packed.unsqueeze(-1) >> shifts) & 3
        return levels[codes.flatten(-2)[..., :width]]

    def lookup():
        return decode_int2(packed, levels, width)

    correct = torch.equal(reference(), lookup())
    runs = {"shift_mask": [], "byte_table": []}
    methods = (("shift_mask", reference), ("byte_table", lookup))
    for trial in range(repeats):
        for name, fn in (methods if trial % 2 == 0 else reversed(methods)):
            if device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            fn()
            if device == "cuda":
                torch.cuda.synchronize()
            runs[name].append((time.perf_counter() - start) * 1000)
    medians = {key: statistics.median(samples) for key, samples in runs.items()}
    return {"ok": correct, "correct": correct, "device": device, "rows": rows,
            "values_per_row": width, "repeats": repeats, "median_ms": medians,
            "speedup": medians["shift_mask"] / medians["byte_table"]}
