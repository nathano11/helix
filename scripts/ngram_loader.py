#!/usr/bin/env python3
"""Targeted loader fixes for the Qwen4 PLE n-gram embedding on the DGX Spark.

transformers 5.26 loads the parameter '...ple_embedding.ngram_embedding.weight',
a 38.15 GiB BF16 embedding stored as 128 'shard_*.weight' checkpoint tensors,
through a WeightConverter(source_patterns="ngram_embedding.shard_*.weight",
target_patterns="ngram_embedding.weight", operations=[Concatenate(dim=0)],
force_cpu=True).

Finding 1 (2026-12-06 10:00-10:25 OOMs): the stock flow materialises every
checkpoint shard on the CPU before concatenating, then torch.cat-s a 38.15 GiB
CPU destination and finally copies that to the GPU, peaking around 76 GiB of
host memory. install() patches only that conversion so the fused tensor is
allocated once directly on the target device and each checkpoint row slice is
streamed into place.

Finding 2 (10:25 OOM at 55/975): modeling_utils.caching_allocator_warmup()
allocates a throw-away tensor of the full device-side model size (~105.8 GiB)
to pre-reserve the caching allocator. On the GB10 unified-memory box that
commits the shared CPU+GPU pool instead of merely reserving an HBM allocator
block, so install() also no-ops the warmup by default.

Finding 3 (11:5x, THIS was the remaining ~1:1 host-anon shadow). The loader did
NOT retain CPU copies of the parameters: the shadow came from the *safetensors
mmap reader itself*. /proc/self/smaps_rollup showed that copying a
mmap-backed ('backend="mmap"') checkpoint tensor to cuda:0 makes the file pages
resident as ANONYMOUS memory (ext4, GB10 kernel) and they are never released:
6 distinct 320 MiB shard slices grew proc Anonymous 0.26 -> 2.08 GiB while the
GPU held 1.79 GiB, and dropping every tensor (plus gc + empty_cache) returned
nothing. The same slices read with backend="pread" behave correctly: the
materialised CPU tensor is real anonymous memory that is freed right after the
H2D copy (0.26 -> 0.59 during, -> 0.29 after; three shards, no growth). So
install() forces the pread backend on transformers' safetensors reader and
streams the fused n-gram embedding straight from the checkpoint, one 320 MiB
CPU shard at a time, instead of letting the loader materialise all 128 shards
(38.15 GiB) in the thread-pool futures.

Everything else continues to go through stock transformers: each parameter is
materialised through the stock converter machinery and copied to the device,
but now from pread-owned buffers instead of mmap pages.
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


def _drop_future_result(future):
    """Release the tensor a resolved concurrent.futures.Future keeps alive.

    A Future keeps its worker result in its result slot for as long as the
    Future object lives; for the fused n-gram conversion that is a 320 MiB CPU
    shard copy held len(shards) times (38.15 GiB). Clearing the slot is what
    actually frees it.
    """
    if not isinstance(future, Future):
        return
    try:
        if future.done() and not future.cancelled():
            future._result = None  # noqa: SLF001 - stdlib Future result slot
    except AttributeError:
        pass


def _is_ngram_converter(conv) -> bool:
    target_patterns = getattr(conv, "target_patterns", ()) or ()
    return bool(getattr(conv, "force_cpu", False)) and any(
        _TARGET_HINT in pattern for pattern in target_patterns
    )


class _Installed:
    """Handle returned by install(); holds the patched globals."""

    def __init__(self, dest_device, original_add, original_convert, original_warmup,
                 original_safe_open, modeling_utils_module):
        self.dest_device = dest_device
        self._original_add = original_add
        self._original_convert = original_convert
        self._original_warmup = original_warmup
        self._original_safe_open = original_safe_open
        self._modeling_utils = modeling_utils_module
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
        if self._original_safe_open is not None:
            modeling_utils.safe_open = self._original_safe_open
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
            if key in ("MemAvailable", "MemFree", "SwapFree", "SwapTotal", "AnonPages"):
                parts.append((key, int(rest.split()[0]) if rest.split() else 0))
    except OSError:
        return ""
    info = dict(parts)
    swap_used = (info.get("SwapTotal", 0) - info.get("SwapFree", 0)) / 1048576.0
    return (
        f"[ngram-loader {tag}] host_avail={info.get('MemAvailable', 0) / 1048576.0:.1f}GiB "
        f"host_free={info.get('MemFree', 0) / 1048576.0:.1f}GiB "
        f"anon={info.get('AnonPages', 0) / 1048576.0:.1f}GiB "
        f"swap_used={swap_used:.2f}GiB"
    )


def _collect_entries(conv, layer_name):
    """Pop (shard_index, source_key, pending) triples from the converter."""
    entries = []
    for pattern in list(conv.collected_tensors):
        for item in conv.collected_tensors.pop(pattern):
            if isinstance(item, tuple) and len(item) == 2:
                source_key, pending = item
            elif isinstance(item, str):
                source_key, pending = item, None
            else:
                raise RuntimeError(
                    "ngram_loader: unexpected collected tensor for "
                    f"{layer_name!r}: {type(item)!r}"
                )
            match = _SHARD_RE.search(source_key)
            if match is None:
                raise RuntimeError(
                    f"ngram_loader: cannot derive shard index from {source_key!r}"
                )
            entries.append((int(match.group(1)), source_key, pending))
    entries.sort(key=lambda entry: entry[0])
    if not entries:
        raise RuntimeError(f"ngram_loader: no shards collected for {layer_name!r}")
    return entries


def _stream_fused_from_checkpoint(entries, layer_name, dest_device, checkpoint_dir, weight_map):
    """Read the shards with the pread backend and fill the fused tensor on device.

    pread (instead of mmap) is what removes the host-anon shadow: each shard is a
    real anonymous 320 MiB CPU buffer that dies right after its H2D copy, instead
    of leaving the mmap pages charged as anonymous memory forever.
    """
    import torch
    from safetensors import safe_open

    n_shards = len(entries)
    handles = {}

    def read(source_key):
        shard_file = weight_map[source_key]
        handle = handles.get(shard_file)
        if handle is None:
            path = str(Path(checkpoint_dir) / shard_file)
            handle = safe_open(path, framework="pt", device="cpu", backend="pread")
            handles[shard_file] = handle
        return handle.get_tensor(source_key)

    first_index, first_key, _ = entries[0]
    first = read(first_key)
    rows, dim = int(first.shape[0]), int(first.shape[1])
    total_rows = rows * n_shards
    print(_mem_line("before-alloc"), flush=True)
    print(
        f"[ngram-loader] allocating fused embedding {layer_name} "
        f"shape=({total_rows}, {dim}) dtype={first.dtype} device={dest_device} "
        f"({total_rows * dim * first.element_size() / 2**30:.2f}GiB) from {n_shards} shards "
        f"({rows} rows each, pread)",
        flush=True,
    )
    seen = set()
    try:
        fused = torch.empty((total_rows, dim), dtype=first.dtype, device=dest_device)
        for index, source_key, _pending in entries:
            if index in seen:
                raise RuntimeError(f"ngram_loader: duplicate shard index {index} ({source_key!r})")
            seen.add(index)
            if index >= n_shards:
                raise RuntimeError(f"ngram_loader: shard index {index} out of range {n_shards}")
            tensor = first if index == first_index else read(source_key)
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
    finally:
        for handle in handles.values():
            try:
                handle.__exit__(None, None, None)
            except Exception:  # noqa: BLE001 - closing a read handle must not mask errors
                pass
    del first
    expected = set(range(n_shards))
    if seen != expected:
        raise RuntimeError(
            f"ngram_loader: collected shards {sorted(seen)} are not 0..{n_shards - 1}"
        )
    if dest_device != "cpu" and hasattr(torch, "cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    print(_mem_line("after-fused"), flush=True)
    print(
        f"[ngram-loader] fused embedding ready on {fused.device} "
        f"shape={tuple(fused.shape)} dtype={fused.dtype}",
        flush=True,
    )
    return fused


def _stream_fused_from_futures(entries, layer_name, dest_device):
    """Fallback used when the checkpoint index is unavailable (never in production)."""
    import torch

    first_index, first_key, first_pending = entries[0]
    first = _resolver(first_pending)
    if first is None:
        raise RuntimeError(f"ngram_loader: shard 0 of {layer_name!r} resolved to None")
    rows, dim = int(first.shape[0]), int(first.shape[1])
    n_shards = len(entries)
    total_rows = rows * n_shards
    print(_mem_line("before-alloc"), flush=True)
    print(
        f"[ngram-loader] allocating fused embedding {layer_name} "
        f"shape=({total_rows}, {dim}) dtype={first.dtype} device={dest_device} "
        f"({total_rows * dim * first.element_size() / 2**30:.2f}GiB) from {n_shards} shards "
        f"({rows} rows each, futures)",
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
        tensor = first if index == first_index else _resolver(pending)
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
        _drop_future_result(pending)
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


def install(dest_device=None, disable_alloc_warmup=True, checkpoint_dir=None,
            safetensors_backend="pread"):
    """Patch the transformers loader for the Qwen4 n-gram embedding and the mmap shadow.

    dest_device is where the fused parameter must end up (usually the device_map
    target, e.g. "cuda:0"). disable_alloc_warmup no-ops the pre-load
    caching-allocator reservation, which on a 121.7 GiB unified-memory GB10
    commits ~105.8 GiB before any weight is loaded. safetensors_backend forces
    the checkpoint reader backend; "pread" avoids the mmap host-anon shadow
    described in the module docstring ("mmap", the stock behaviour, leaks the
    checkpoint pages as anonymous memory on this kernel). Nothing else changes.
    """
    import transformers.core_model_loading as cml

    if getattr(cml, "_ngram_loader_installed", False):
        raise RuntimeError("ngram_loader.install() called twice")
    cml._ngram_loader_installed = True

    device = dest_device if dest_device is not None else "cpu"

    checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir is not None else None
    weight_map = {}
    if checkpoint_dir is not None:
        index_path = checkpoint_dir / "model.safetensors.index.json"
        if index_path.is_file():
            weight_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {}) or {}
            print(
                f"[ngram-loader] checkpoint index: {len(weight_map)} keys from {index_path}",
                flush=True,
            )
    can_stream = bool(weight_map)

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

    # Force the safetensors reader backend. This is Finding 3: with the stock
    # mmap backend every H2D copy of a checkpoint tensor leaves the source file
    # pages charged as anonymous host memory (never released), which is the
    # ~1:1 host shadow that OOM-killed the loader at 409/975.
    from transformers import modeling_utils as _modeling_utils

    original_safe_open = getattr(_modeling_utils, "safe_open", None)
    if safetensors_backend and original_safe_open is not None:
        def _safe_open_forced_backend(*args, **kwargs):
            kwargs["backend"] = safetensors_backend
            return original_safe_open(*args, **kwargs)

        _modeling_utils.safe_open = _safe_open_forced_backend
        print(
            f"[ngram-loader] forcing safetensors reader backend={safetensors_backend} "
            "(mmap backend leaks checkpoint pages as host anon)",
            flush=True,
        )

    def add_tensor(self, target_key, source_key, source_pattern, future):
        if _TARGET_HINT in str(target_key) and _is_ngram_converter(self):
            if can_stream and isinstance(future, Future):
                # We read the shards from the checkpoint ourselves in convert();
                # cancel the queued materialisation so the worker pool never
                # holds 128 x 320 MiB = 38.15 GiB of CPU shard copies.
                try:
                    future.cancel()
                except Exception:  # noqa: BLE001 - already running, GC will drop it
                    pass
                self.collected_tensors[source_pattern].append(source_key)
            else:
                # Defer resolution: keep the checkpoint key next to the pending
                # tensor so the fused destination is filled by shard index.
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
            entries = _collect_entries(self, layer_name)
            if can_stream:
                missing = [key for _i, key, _p in entries if key not in weight_map]
                if missing:
                    raise RuntimeError(
                        "ngram_loader: checkpoint index does not cover "
                        f"{len(missing)} shard keys, e.g. {missing[0]!r}"
                    )
                fused = _stream_fused_from_checkpoint(
                    entries, layer_name, device, checkpoint_dir, weight_map
                )
            else:
                fused = _stream_fused_from_futures(entries, layer_name, device)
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
    return _Installed(
        device, original_add_tensor, original_convert, original_warmup,
        original_safe_open, _modeling_utils,
    )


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
        with safe_open(checkpoint_dir / index[key], framework="pt", backend="pread") as handle:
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
