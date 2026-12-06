#!/usr/bin/env python3
"""Targeted loader fix for the Qwen4 PLE n-gram embedding on the DGX Spark.

transformers 5.26 loads the parameter '...ple_embedding.ngram_embedding.weight',
a 38.15 GiB BF16 embedding stored as 128 'shard_*.weight' checkpoint tensors,
through a WeightConverter(source_patterns="ngram_embedding.shard_*.weight",
target_patterns="ngram_embedding.weight", operations=[Concatenate(dim=0)],
force_cpu=True).

The stock flow is:

  1. every checkpoint shard is materialised as a CPU copy by the reader
     (force_cpu=True forces param_device="cpu"), so all 128 shards (~38.15 GiB)
     accumulate in anonymous host memory before anything else;
  2. Concatenate then allocates the fused destination (~38.15 GiB) and
     torch.cat-s the 128 inputs into it, so the converter alone needs ~76.3 GiB
     of host memory;
  3. accelerate copies the fused tensor to the GPU afterwards
     (param.to(device_map)), so a second ~38.15 GiB copy is transiently live.

On the GB10 Spark (121.7 GiB of *unified* CPU+GPU memory, 105.8 GiB of model
weights) loading the remaining weights at the same time pushes peak demand past
144 GiB and the kernel OOM-kills the loader (journal: 2026-12-06 10:00/10:03/
10:07; pids 3193751/3195557/3196978).

install() monkeypatches core_model_loading.WeightTransform.add_tensor and
WeightConverter.convert for *only* this conversion:

  * shard tensors are collected together with their checkpoint key, then
    resolved one at a time instead of being bulk-materialised;
  * the fused tensor is allocated once, directly on the target device, and each
    shard is copied into its contiguous row slice and released immediately.

Peak extra memory during the conversion drops from ~76 GiB to one shard
(~320 MiB); the result is bit-identical to torch.cat (same shard order, same
dtype, same shape). verify_fused() re-reads shard slices from the checkpoint
and compares them against the loaded parameter.

Second finding (2026-12-06 10:22 OOM): before any conversion, transformers
calls modeling_utils.caching_allocator_warmup(), which allocates a throw-away
tensor of the full on-device model size (~105.8 GiB) to pre-reserve the caching
allocator. On a normal HBM GPU that is just a reservation and the later weights
fill it; on the GB10 unified-memory box the reservation commits ~105.8 GiB of
the 121.7 GiB shared pool immediately, leaving ~4-14 GiB for the safetensors
page cache and the loader's transient buffers, so the kernel starts swapping and
then OOM-kills the loader at 58/975 (journal 10:00/10:03/10:07) and again at
55/975 (journal 10:25:52, anon-rss 14.1 GiB). install() therefore also no-ops the
warmup by default (disable_alloc_warmup=True); it is only a speed optimisation.
"""
from __future__ import annotations

import json
import re
from concurrent.futures import Future
from pathlib import Path

_SHARD_RE = re.compile(r"shard_(\d+)\.weight$")
_TARGET_HINT = "ngram_embedding"


def _resolver(obj):
    """Resolve the three materialisation conventions of core_model_loading."""
    if obj is None:
        return None
    if isinstance(obj, Future):
        return obj.result()
    if callable(obj):
        return obj()
    return obj


def _is_ngram_converter(conv) -> bool:
    target_patterns = getattr(conv, "target_patterns", ()) or ()
    return bool(getattr(conv, "force_cpu", False)) and any(
        _TARGET_HINT in pattern for pattern in target_patterns
    )


class _Installed:
    """Handle returned by install(); holds the patched globals."""

    def __init__(self, dest_device, original_add, original_convert, original_warmup):
        self.dest_device = dest_device
        self._original_add = original_add
        self._original_convert = original_convert
        self._original_warmup = original_warmup
        self._active = True

    def uninstall(self):
        if not self._active:
            return
        import transformers.core_model_loading as cml
        from transformers import modeling_utils

        cml.WeightTransform.add_tensor = self._original_add
        cml.WeightConverter.convert = self._original_convert
        if self._original_warmup is not None:
            modeling_utils.caching_allocator_warmup = self._original_warmup
        self._active = False

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.uninstall()
        return False


def _mem_line(tag: str) -> str:
    parts = []
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, rest = line.partition(":")
            if key in ("MemAvailable", "MemFree", "SwapFree", "SwapTotal"):
                parts.append((key, int(rest.split()[0]) if rest.split() else 0))
    except OSError:
        return ""
    info = dict(parts)
    swap_used = (info.get("SwapTotal", 0) - info.get("SwapFree", 0)) / 1048576.0
    return (
        f"[ngram-loader {tag}] host_avail={info.get('MemAvailable', 0) / 1048576.0:.1f}GiB "
        f"host_free={info.get('MemFree', 0) / 1048576.0:.1f}GiB swap_used={swap_used:.2f}GiB"
    )


def _stream_fused(conv, layer_name, dest_device):
    """Allocate the fused embedding on dest_device and copy shards in place."""
    import torch

    entries = []
    for pattern in list(conv.collected_tensors):
        for item in conv.collected_tensors.pop(pattern):
            if not (isinstance(item, tuple) and len(item) == 2):
                raise RuntimeError(
                    "ngram_loader: unexpected collected tensor for "
                    f"{layer_name!r}: {type(item)!r} (expected (source_key, future))"
                )
            source_key, pending = item
            match = _SHARD_RE.search(source_key)
            if match is None:
                raise RuntimeError(
                    f"ngram_loader: cannot derive shard index from {source_key!r}"
                )
            entries.append((int(match.group(1)), source_key, pending))
    entries.sort(key=lambda entry: entry[0])
    if not entries:
        raise RuntimeError(f"ngram_loader: no shards collected for {layer_name!r}")

    n_shards = len(entries)
    first = _resolver(entries[0][2])
    if first is None:
        raise RuntimeError(f"ngram_loader: shard 0 of {layer_name!r} resolved to None")
    rows, dim = (int(first.shape[0]), int(first.shape[1]))
    total_rows = rows * n_shards

    print(_mem_line("before-alloc"), flush=True)
    print(
        f"[ngram-loader] allocating fused embedding {layer_name} "
        f"shape=({total_rows}, {dim}) dtype={first.dtype} device={dest_device} "
        f"({total_rows * dim * first.element_size() / 2**30:.2f}GiB) from {n_shards} shards "
        f"({rows} rows each)",
        flush=True,
    )
    fused = torch.empty((total_rows, dim), dtype=first.dtype, device=dest_device)

    seen = set()
    for index, source_key, pending in entries:
        if index in seen:
            raise RuntimeError(f"ngram_loader: duplicate shard index {index} ({source_key!r})")
        seen.add(index)
        if index >= n_shards:
            raise RuntimeError(f"ngram_loader: shard index {index} out of range {n_shards}")
        tensor = first if pending is entries[0][2] else _resolver(pending)
        if tensor is None:
            raise RuntimeError(f"ngram_loader: {source_key!r} resolved to None")
        if tuple(tensor.shape) != (rows, dim):
            raise RuntimeError(
                f"ngram_loader: {source_key!r} has shape {tuple(tensor.shape)}, "
                f"expected {(rows, dim)}"
            )
        begin = index * rows
        fused[begin : begin + rows].copy_(tensor)
        del tensor
        if index % 32 == 0:
            print(
                f"[ngram-loader]   shard {index:3d}/{n_shards} copied "
                f"({(index + 1) * rows * dim * first.element_size() / 2**30:.1f}GiB fused so far)",
                flush=True,
            )
    del first
    if dest_device != "cpu" and hasattr(torch, "cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    print(_mem_line("after-fused"), flush=True)
    print(
        f"[ngram-loader] fused embedding ready on {fused.device} "
        f"shape={tuple(fused.shape)} dtype={fused.dtype}",
        flush=True,
    )
    return fused


def install(dest_device=None, disable_alloc_warmup=True):
    """Patch the transformers loader so the Qwen4 n-gram embedding streams in place.

    dest_device is where the fused parameter must end up (usually the device_map
    target, e.g. "cuda:0"). disable_alloc_warmup no-ops the pre-load
    caching-allocator reservation, which on a 121.7 GiB unified-memory GB10
    commits ~105.8 GiB before any weight is loaded. Nothing else changes.
    """
    import transformers.core_model_loading as cml

    if getattr(cml, "_ngram_loader_installed", False):
        raise RuntimeError("ngram_loader.install() called twice")
    cml._ngram_loader_installed = True

    device = dest_device if dest_device is not None else "cpu"

    original_add_tensor = cml.WeightTransform.add_tensor
    original_convert = cml.WeightConverter.convert
    original_warmup = None
    if disable_alloc_warmup:
        from transformers import modeling_utils

        original_warmup = getattr(modeling_utils, "caching_allocator_warmup", None)
        if original_warmup is not None:
            def _no_alloc_warmup(model, expanded_device_map, hf_quantizer=None):
                # On unified CPU+GPU memory the warmup's throw-away full-model
                # reservation commits the pool instead of merely reserving an
                # HBM allocator block, starving the safetensors page cache.
                print(
                    "[ngram-loader] caching_allocator_warmup disabled "
                    "(unified-memory box: avoid a ~105.8 GiB pre-reservation)",
                    flush=True,
                )

            modeling_utils.caching_allocator_warmup = _no_alloc_warmup

    def add_tensor(self, target_key, source_key, source_pattern, future):
        if _TARGET_HINT in str(target_key) and _is_ngram_converter(self):
            # Defer resolution: keep the checkpoint key next to the pending tensor
            # so the fused destination can be filled by shard index, not by luck.
            self.collected_tensors[source_pattern].append((source_key, future))
            self.layer_targets[target_key].add(source_key)
            return
        return original_add_tensor(self, target_key, source_key, source_pattern, future)

    def convert(self, layer_name, model=None, config=None, hf_quantizer=None, loading_info=None):
        if (
            _TARGET_HINT in str(layer_name)
            and _is_ngram_converter(self)
            and self.quantization_operation is None
        ):
            fused = _stream_fused(self, layer_name, device)
            # Stock WeightConverter.convert() expands the op's target-pattern key
            # back to the full parameter name (prefix + pattern + suffix). Our
            # streaming op skips that machinery, so hand back the full name
            # directly: layer_name is the target key from param_name_to_load.
            return {layer_name: fused}
        return original_convert(
            self,
            layer_name,
            model=model,
            config=config,
            hf_quantizer=hf_quantizer,
            loading_info=loading_info,
        )

    cml.WeightTransform.add_tensor = add_tensor
    cml.WeightConverter.convert = convert
    print(
        f"[ngram-loader] installed streaming converter (fused embedding -> {device})",
        flush=True,
    )
    return _Installed(device, original_add_tensor, original_convert, original_warmup)


# ---------------------------------------------------------------------------
# post-load verification
# ---------------------------------------------------------------------------


def _index_for(checkpoint_dir: Path) -> dict:
    index_path = checkpoint_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        return {}
    return json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})


def verify_fused(model, checkpoint_dir, shard_checks=(0, 1, 64, 127)) -> bool:
    """Compare the loaded fused parameter against slices of the original shards.

    The loader is allowed to be clever, but the result must be exactly what
    torch.cat would have produced: same row count, same dtype, and the same rows
    from the same checkpoint shard in the same slice.
    """
    import torch
    from safetensors import safe_open

    checkpoint_dir = Path(checkpoint_dir)
    params = dict(model.named_parameters())
    names = [name for name in params if name.endswith("ngram_embedding.weight")]
    if not names:
        raise RuntimeError("ngram_loader.verify_fused: parameter not found in the model")
    name = names[0]
    weight = params[name].detach()
    print(
        f"[ngram-loader] verify {name}: shape={tuple(weight.shape)} dtype={weight.dtype} "
        f"device={weight.device}",
        flush=True,
    )
    index = _index_for(checkpoint_dir)
    shard_keys: dict[int, str] = {}
    for key in index:
        match = re.search(r"ngram_embedding\.shard_(\d+)\.weight$", key)
        if match is not None:
            shard_keys[int(match.group(1))] = key
    if not shard_keys:
        print("[ngram-loader] verify: no shard keys in the safetensors index; skipped", flush=True)
        return True
    n_shards = len(shard_keys)
    rows, dim = int(weight.shape[0]), int(weight.shape[1])
    if rows % n_shards != 0:
        raise RuntimeError(f"ngram_loader.verify_fused: {rows} rows not divisible by {n_shards} shards")
    rows_per_shard = rows // n_shards
    failures = []
    for shard in shard_checks:
        if shard not in shard_keys:
            failures.append(f"shard {shard} missing from index")
            continue
        key = shard_keys[shard]
        with safe_open(checkpoint_dir / index[key], framework="pt") as handle:
            reference = handle.get_tensor(key)
        if tuple(reference.shape) != (rows_per_shard, dim):
            failures.append(f"shard {shard} shape {tuple(reference.shape)} != {(rows_per_shard, dim)}")
            continue
        begin = shard * rows_per_shard
        loaded_head = weight[begin : begin + 3].to("cpu", copy=True)
        loaded_tail = weight[begin + rows_per_shard - 3 : begin + rows_per_shard].to("cpu", copy=True)
        if not torch.equal(loaded_head, reference[:3].to(loaded_head.dtype)):
            failures.append(f"shard {shard} head rows differ")
        if not torch.equal(loaded_tail, reference[-3:].to(loaded_tail.dtype)):
            failures.append(f"shard {shard} tail rows differ")
        del reference
    if failures:
        raise RuntimeError("ngram_loader.verify_fused FAILED: " + "; ".join(failures))
    print(
        f"[ngram-loader] NGRAM_VERIFY_OK {n_shards} shards x {rows_per_shard} rows, "
        f"checked {list(shard_checks)}",
        flush=True,
    )
    return True
