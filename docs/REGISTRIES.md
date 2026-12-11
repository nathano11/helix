# One codec registry, one tool registry (first additive step)

Consolidation workstream 2 (`docs/CONSOLIDATION_CENSUS.md` sections 3.4, 3.5, 5 items 11-12, 7 wild bets 2 and 5).
Everything here is **new files only**; no existing module was edited and nothing imports the new modules yet.
Parity rule (AGENTS.md): nothing replaces a codec implementation until measured parity is shown; this step only
*names* things.

| file | what |
|---|---|
| `qwen_learning/codec_registry.py` | stdlib-only table `name -> module:symbol` (lazy), metadata, `resolve / resolve_loader / list_codecs / canonical / get_spec / all_names` |
| `scripts/tool_registry_diff.py` | stdlib-only script: collects every tool-schema source (CPU import, per-source try/except), emits JSON + Markdown |
| `qwen_learning/tool_aliases.py` | DATA only: 17 proposed aliases (old tool name -> canonical `harness_tools` name), plus a "needs a human decision" list |
| `tests/test_codec_registry.py` | 355 collected (284 pass + 71 import-probe tests that run unless `HELIX_REGISTRY_SKIP_IMPORT=1`) |
| `tests/test_tool_registry_diff.py` | 22 tests |
| `tests/test_codec_equivalence_probes.py` | 8 tests: falsifiable CPU probes behind section 5 |

## 1. Codec registry design

* **One table, `_SPECS`, built from `_add(name, domain, "module:symbol", status, ...)` rows.** `CodecSpec` is a frozen dataclass:
  `name, domain (weights|kv|activations|media|wire), target, loader, status (live|experimental|test-only|selector),
  namespace, aliases, bpw (+ bpw_source file:line), gpu (none|optional|required), family, kind (codec|family|format_tag|lane|selector),
  code (integer id in its namespace), magic, ggml_type, routes_to, reach (one-line evidence for the status), summary, notes`.
* **Import discipline.** The module imports only `importlib / sys / dataclasses / pathlib`. Targets are imported by
  `resolve()` on demand. `scripts.*` targets work because `resolve` puts the repo root on `sys.path` (`scripts/` is a namespace package).
  A test loads the file standalone in a subprocess and asserts that none of torch / numpy / triton / safetensors / gmpy2 /
  transformers is in `sys.modules`. **Caveat (census finding, confirmed):** `import qwen_learning.codec_registry` runs
  `qwen_learning/__init__.py`, which imports `arms` (numpy + gmpy2). torch stays out (tested), numpy does not. Making `__init__`
  lazy (census section 2.5) is a one-line change that would make the package import numpy-free too.
* **Namespaces.** `core` is the default. Id-space-incompatible names live in their own namespace and must be qualified:
  `hlxv:` (HLXV wire frames), `dual:` (disaggregated-fabric packets), `wirefmt:` (vVRAM expert wire formats), `kvpage:`
  (KV page format tags), `uva:` and `slab:` (runtime tensor-payload tags), `lane:` (omni routing lanes). A bare name never falls
  through: `get_spec("zlib")` raises `UnknownCodec` and says `did you mean hlxv:zlib, dual:zlib`.
* **Canonical vs alias.** An alias is a name for the *same* thing as far as the code shows (`cold_shared_basis_leech24_tans` ->
  `leech24_tans`; GGML constants `GGML_TYPE_HLX_E8_1BIT` -> `e8_1bit`; `wave22c_ultra_squeeze_v3` -> `ultra_squeeze_v3`). Where
  the relation is only suggestive, the entries stay **separate** and the `notes` field says so (`e8` in the media runtime vs
  `e8_lattice`; `e8_2bit_spin8_hifi` vs `e8_2bit`). Lookup is case-insensitive and whitespace tolerant.
* **Selectors.** `auto` in `PLE_CODECS` is registered with `status="selector"`, `target=None`; `resolve("auto")` raises
  `SelectorNotResolvable`. Modes that are not codecs (`SPEED_CODESIGN_MODES`, `VORONOI_HEAL_MODES`, `OT_ALIGN_METHODS`,
  `COMPRESS_MODES`) are deliberately not registered.
* **Status vocabulary (reachability, not "enabled by default")**: `live` = the target module is imported at module level, directly or
  transitively, by `scripts/serve_compressed_5090.py` or a unit/service entry; `experimental` = only lazy / flag-gated / CLI /
  string-launch edges; `test-only` = census status; the `reach` field cites the evidence. `gpu` values came from reading the code
  (an independent junior checked nine of the modules); `optional` means "CUDA accelerates, a CPU path exists", `required` means no CPU
  path (Triton megakernel / cubin / UVA / slab tags).

Counts (as of this tree): **82 canonical entries / 119 lookup keys** in 8 namespaces (`core` 53, `dual` 7, `lane` 5, `slab` 4, `hlxv` 4, `kvpage` 3,
`uva` 3, `wirefmt` 3); by domain weights 46, wire 14, kv 11, media 10, activations 1; by status experimental 43, live 21, test-only 17, selector 1.
**118 names discovered by static parsing of the existing lists all resolve** (list below), and all **72 distinct targets/loaders import on CPU** (about 5 s total).

Lists parsed by the test (`tests/test_codec_registry.py::_discover`): `PLE_CODECS`, `UNIFIED_CODECS`, `COLD_CODECS`, `WARM_CODECS`,
`_COLD_PAYLOAD_BPW`, `_WARM_PAYLOAD_BPW`, every slot `"kind"` string, `_SUPPORTED_COMPRESSED_CODECS`, every `quant_formats=` tuple,
`SUPPORTED_HOT_CODECS`, `SUPPORTED_RESIDUAL_CODECS`, omni v2 `CODEC_*`, every `codec=` / `lane=` keyword in `stream_compress_omni_media.py`,
`GGML_TYPE_HLX_*`, `CODEC_NAME_TO_CODE` (hlxv), dual `CODEC_*`, `WIRE_FMT_*`, `KV_FORMAT_TO_CODE`, `QUANT_FORMAT_TO_CODE`, `SLAB_FORMAT_NAME_TO_CODE`.
A name added to any of those lists without a registry row now fails a test. The nominal bits/weight in the registry are checked against the
dict values in the hf stream, and the ggml / wire integer ids against the constants in the code.

### How future code registers a codec
1. Add one `_add("name", "<domain>", "package.module:symbol", "<status>", ...)` row in `codec_registry.py`. Give it `reach` (why this status),
   `summary`, `gpu`, aliases for every spelling that already exists in the code, `bpw` + `bpw_source` only if the code states a number.
2. If it has its own integer-id table (wire, tags), give it a **namespace** instead of reusing the core one.
3. Run `pytest tests/test_codec_registry.py`. The test fails if the symbol does not exist, does not import on CPU, if an alias collides in
   its namespace, or if a name in an existing list has no row.
4. There is intentionally **no runtime `register()`**: a registry you can mutate at import time reintroduces import-order bugs and torch
   imports. If a plug-in system is ever needed it should build a second table, not mutate this one.

## 2. Tool registry design

`harness_tools.harness_tools_schema()` (87 tools) remains the survivor. `scripts/tool_registry_diff.py` shows how far the rest of the repo is from it.

Sources and what the script found (12 sources; one runtime source is empty without `--state-dir`):

| source | role | tools |
|---|---|---|
| `harness_tools` | registry | 87 |
| `agent_hierarchy` / `scheduler_tools` / `agent_app_builder` / `self_awareness` | absorbed (must be subset, identical schema) | 7 / 4 / 10 / 2 |
| `chat_tools_operator` / `chat_tools_member` | role views (+ the 7 `solve_*`) | 94 / 59 |
| `omni_harness` | island | 8 |
| `team_mcp` | island (own dispatch) | 10 |
| `mcp_arms` | island: what `mcp.py` really serves | 7 |
| `specialists` | island, static parse of `tool_name` | 6 |
| `extensions` | runtime `ext_*` tools | 0 (state-dependent) |

118 unique names; **0 name-level schema clashes** (absorbed sources are byte-for-byte the same shape as the registry, the 4 tools whose
member-role view differs are intentional enum narrowing: `harness_coding_bench`, `harness_comfyui`, `harness_frontier`, `harness_self_improve`);
**21 names missing in the registry**: omni 8, `solve_*` 7, `specialist_*` 6 (the team_mcp 10 and the 7 agent tools are covered by aliases);
1 name-similarity near-duplicate (`harness_generate_image` ~ `omni_image_generate`) and **5 capability groups** where the same job is exposed by
two or three name families (image, speech, music, 3d, video: `harness_generate_*` / `omni_*` / `specialist_*`).

Output: `python scripts/tool_registry_diff.py [--json-out F] [--md-out F] [--format json|md] [--state-dir D]`. Output is deterministic (sorted, no
timestamps, no absolute paths); a test runs it twice and compares bytes. Exit 0, or 3 when a source failed to import (the report says which).

### How future code registers a tool
Not wired yet. The target (census 3.5 step 2) is `register(registry)` per module that returns `(schema, handler, policy)` triples, with the
rules enforced by the diff script/tests: unique name, namespace prefix (`harness_`, `omni_`, `solve_`, `specialist_`, `ext_`), the schema shape
the diff script fingerprints (properties' type/enum/bounds + required), and an alias entry for any rename. A rename = add a row to
`qwen_learning/tool_aliases.py`; the test checks that the target exists in the schema, that preset `op` values are in the target's enum, and that
renamed arguments exist.

## 3. Migration plan (call sites, order, gates)

None of this is done. Every step is independently revertible and must not run while the official benchmark is active.

**Codecs**

| # | call site | change | gate before merging |
|---|---|---|---|
| 0 | `qwen_learning/__init__.py` | lazy `__version__` (census 2.5), so `qwen_learning.codec_registry` is numpy-free | `pytest tests/test_codec_registry.py::test_package_import_does_not_import_torch`; extend the test to assert numpy |
| 1 | `scripts/stream_compress_hf_model.py:129-170` | replace the tuples by registry-derived tuples; argparse `choices=` (9420, 9483, 9490, 9507) keep identical values | golden test: derived tuples `==` the current literals; `tests/test_stream_compress_hf_model*.py` |
| 2 | same file, `_unpack_cold_slot` (~4166-4184) | if-chain -> `resolve_loader(kind)`; unknown kind still raises `ValueError` with the same text | per-kind serialize->load round trip (exists in the hf stream tests); `tests/test_serve_compressed_5090.py` (CPU) |
| 3 | `compressed_media_specialists_runtime._SUPPORTED_COMPRESSED_CODECS` (125-138) | derive from registry (media domain + aliases) | **fail-closed allow-list: derived set must equal the literal set exactly**; `test_compressed_media_specialists*`, `test_specialist_model_orchestrator*` |
| 4 | `stream_compress_omni_media.py` lane enum/if-chain (524, 591-752) and omni v2 `CODEC_*` (125-128) | lanes via `lane:` namespace, codec constants from registry | `tests/test_stream_compress_omni_media.py`, `tests/test_blackwell_omni_media_compressor_v2.py` |
| 5 | `export_helix_gguf.py:74-101` vs `cpp/helix_ggml/ggml_helix_e8.h` | registry `ggml_type` / block bytes cross-checked against both (already tested for the python side) | `tests/test_helix_ggml_export.py` |
| 6 | wire: `blackwell_cluster_vvram_fabric`, `dual_blackwell_disagg_spec_fabric` | use `hlxv:` / `dual:` names; **never renumber** | their fabric tests |
| 7 | FP8 / NVFP4 / tANS / Voronoi encoder dedupe | one at a time, behind a cross-decode matrix (extend `scripts/backend_parity.py`-style harness into `codec_parity.py`) | bit-exact vs the retained reference **including the tie behaviour in section 5**, `test_blackwell_turbo_e8_codec.py:201` |

**Tools**

| # | call site | change | gate |
|---|---|---|---|
| 1 | CI/pre-merge | run `tool_registry_diff.py` and fail on a non-empty `collisions`, or on a new unaliased `missing_in_registry` outside `omni_/solve_/specialist_` | `tests/test_tool_registry_diff.py` |
| 2 | `harness_tools.harness_tools_schema` | iterate plugins instead of the hand-written `try: from .x import get_*_schemas` blocks (:394-420) | `test_harness_tools.py`, `test_chat_tools.py`; absorbed sources must stay identical (already tested) |
| 3 | `omni_harness.omni_harness_tools_schema` (8) | register as the `omni_` plugin namespace (names kept); resolve the image/speech/music capability groups by a decision, not an alias | `test_omni_*`, `/api/omni/tools` unchanged |
| 4 | `chat_tools` | add the 7 `solve_*` as a registered plugin so the view stops injecting them | `test_chat_tools.py` |
| 5 | `team_mcp` | fold into `mcp.py` behind a toolset flag; **alias layer must implement the routes/value maps in `tool_aliases.py`, not just rename** | `test_team_*`, `test_mcp*.py` |
| 6 | `harness_agent_*` | alias layer + the missing team features (census 3.1 step 2) first; only then route | `test_agent_hierarchy.py`, `test_team_coordination.py`, `test_autonomy_wiring.py` |
| 7 | custom-tool systems | retire one (a human decision; see `NEEDS_DECISION`) | `test_extensions.py`, `test_agent_app_builder.py` |

## 4. Surprises

**Codecs**
1. **Five more name tables than the census lists**, three of them with *conflicting integer ids*: `KV_FORMAT_TO_CODE` (kv pager), `QUANT_FORMAT_TO_CODE`
   (UVA engine), `SLAB_FORMAT_NAME_TO_CODE` (NVMe slab), on top of the two wire registries. `fp8` is id 1 / 1 / 0, `int4` 2 / 2 / 1, `bf16` 0 / 0 / 3.
   Wire: `zlib` is 3 in HLXV and 1 in the dual fabric; `zstd` is 1 and 2. They sit in separate namespaces on purpose.
2. **Name collisions that look like aliases but are not.** The slab table maps `"e8_2bit"` to the LUT2 payload tag and `"nvfp4"` to the INT4 tag; the UVA table
   maps `"fp16"`/`"raw_fp16"` to the *bf16* id. Registering those as aliases of the core codecs would have been wrong; they are aliases inside `slab:` / `uva:` only.
3. `compressed_media_specialists_runtime`'s allow-list uses wave-numbered ids; two of them have emitters that I could only trace by name
   (`wave8c_vocab_ple_e8_tans` ~ `ple_e8_tans`; the byte-level identity of the two emitters was not verified, so the alias is a name-level claim).
4. `e8_lattice` is one slot `kind` shared by `e8_1bit`, `e8_1p6bit` and `e8_2bit` (a `mode` field selects); a second label, `e8_2bit_ldlq`, is written as `hero_codec`
   (hf stream :1365) but is in no list.
5. `auto` (PLE) is a selector; `lossless_bf16_fallback` is accepted by the media allow-list and emitted only at `stream_compress_omni_media.py:3024`.
6. Not codecs, left out on purpose: `learned_fractal_kv_pager` (a tier pager), `quantize.py`, `compact_arm.py`, `dyadic.py`.
7. The omni voice codec (`E8VOIC01/E8VFRM01/E8VDNA01`) is not in the media allow-list, and the omni v2 compressor (the only place `lut2_stage1/2` and `fp8_e4m3` are
   defined) is test-only; I did not exhaustively search for a live emitter of `fp8_e4m3`.
8. `import qwen_learning.<anything>` pulls numpy + gmpy2 (confirmed with `sys.modules`); see section 1.

**Tools**
1. **`mcp.py` does not serve harness tools.** `_tools_list` serves `arms.tools_schema()`: the 7 `solve_*` math tools (including `solve_sat` and `solve_game_episode`), dispatched to
   `arms.dispatch`. The same 7 are appended to the chat views by `chat_tools`. They exist in no harness schema.
2. **A pure rename alias layer would be broken for 4 of the 17 aliases, and lossy for 10.** An independent junior checked each alias against the code (file:line in the
   junior's report; summarised in `tool_aliases.py`): `team_set_mode` with `template_id` would silently set topology `flat`; `harness_agent_delegate` would fail every call
   (target requires a non-empty `title`; the old tool executes the task, the team tool only records it); `harness_agent_message` needs routing by `op` (`inbox` -> `harness_team_read`,
   `chat` has no target); `harness_board_read` pages the *newest* window where the board pages the *oldest*; `team_read` silently drops `mark_read`; `harness_agent_control`'s
   `update_notes` must not map to `update` (success with no effect). The name-based diff cannot see any of this (it compares parameter names only), which is why the alias data
   has `routes`, `value_map`, `derived_args` and a `fidelity` grade.
3. Depth/limits differ: hierarchy depth 8 vs team `MAX_TIERS=3`; board text cap 32000 vs team 4000; board `seq` contiguous vs team event counter with gaps.
4. Capability duplication is by *job*, not by name: image / speech / music / 3d / video each exist as `harness_*`, `omni_*` and `specialist_*` with different schemas; `harness_omni_generate`
   is a fourth entry point. Not aliasable without a decision.
5. Wild bet 2 of the census ("the diff is only omni 8 + team_mcp"): **falsified in detail**: 21 unregistered names (omni 8, solve 7, specialists 6), but 0 schema clashes among the
   names that exist in several sources.

## 5. Shortcuts and bold findings (each with its check)

Run on CPU, small random tensors, each well under a minute. A junior produced the numbers; the lead re-ran both probe scripts and got the same figures, then turned the claims into tests.

1. **`torch_int2.decode_int2` is bit-identical in layout to `packed_int2._pack_2bit_codes`** (census open question 5). The junior probe covered seven shapes (including lengths not divisible by 4), two
   codebooks and all 256 byte values: 0 mismatches; the committed test covers five shapes. So `packed_int2` + `torch_int2` is one codec with a numpy and a torch decoder, and they can share a registry entry (they do:
   `packed_int2_mlp` with loader `torch_int2:decode_int2`). Check: `pytest tests/test_codec_equivalence_probes.py -k int2`.
2. **The "~15 FP8-E4M3 copies" are not one codec.** Against `torch.tensor.to(torch.float8_e4m3fn)`:
   * torch-backed paths of `blackwell_compression_time_speed_codesign` and `blackwell_iqhq_to_speedpack_compiler` (per-row and batch) and `blackwell_hlx_ir_ptx_supercompiler.quantize_ocp_fp8_e4m3fn_f64`: **bit-exact** on random, exactly-representable and all-ties inputs (codesign and iqhq are bit-identical to each other);
   * their **numpy fallbacks** break ties *down* (512 of 1024 tie codes differ; dequantised error up to 32) and encode -0.0 as +0;
   * `blackwell_elastic_vram_uva_engine.quantize_fp8_e4m3fn_np` and `blackwell_compressed_wire_vvram_cubin.encode_fp8_e4m3fn_positive_u8_np` break ties *up* (`searchsorted(side="right")`, 504/1024 and 65/12421 codes differ);
   * `iqhq._encode_fp8_positive_u8_np` breaks ties *down* (63/12421).
   So the dedupe has to pick tie-to-even (the hardware/torch behaviour) and **change** three encoders, i.e. it is not behaviour-preserving for them. Check: `pytest tests/test_codec_equivalence_probes.py -k "fp8 or tie"`.
   Not tested: zero rows, NaN/Inf handling, values above 448 in per-row encoders; the fallback branches of hlx and uva.
3. `blackwell_turbo_e8_codec` vs `tans_lattice_codec` bit-exactness is already covered by `test_blackwell_turbo_e8_codec.py:201`; I did not duplicate it.
4. Not done (needs the GPU lane or the Spark): any cross-decode of the C `cpp/helix_ggml` implementation, any GPU parity.

## 6. What the juniors and interns did, and how it was verified

* Junior 1 (numeric probes): int2 layout and the FP8 copies. Scripts are in `...\Temp\opencode\registries\probe_*.py`. Verified by the lead re-running `probe_a_int2.py` and `probe_b_fp8.py torch` (identical numbers) and then encoding the claims as tests that pass.
* Junior 2 + intern lane: nine one-line module descriptions drafted one request at a time by `scripts/local_agent.py --intern` (9/9 succeeded). The junior verified each against the code: 3 accurate, 6 partly accurate; **8 of 9 needed a correction** (overclaims such as "exact", "zero-recall-loss", "~4.5 bits/weight" for a bundle with fp16 SVD factors were dropped; one intern called a pager a compressor). The final texts and the GPU classification (all 9 `optional`, from reading the code, not run) went into the registry. Description file: `...\registries\descriptions.json`.
* Junior 3: verified the 17 alias drafts against the code and found 10 corrections (section 4, tool surprise 2). The lead applied them to `tool_aliases.py` and added `routes`, `value_map`, `derived_args`; the junior also ran the diff script twice and got byte-identical output (SHA-256 equal).
* The lead wrote the registry, script, tests and this document, parsed every list statically, and ran all test files (results in the handoff report).
* Caveat on `status`/`gpu`: derived from the census graph plus reading; nothing here proves a codec is *used* by default.
