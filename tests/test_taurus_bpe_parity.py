"""Parity test: native/taurus_bpe (C11) vs the Qwen4 tiktoken reference.

Builds native/taurus_bpe_cli with whatever C compiler is available (env CC, gcc, clang, cc, or a
miniforge mingw gcc) and checks exact token-ID parity, decode parity and NFC against Python on a
fixed, deterministic corpus subset.  Skips with a reason if there is no compiler, no tiktoken, or no
model directory (state/compressed/Qwen4-35B-A3B-E8-IQHQ, or env TAURUS_BPE_MODEL_DIR).

CPU only.  The RTX 5090 is reserved for the benchmark server, so the GPU is hidden here.
"""
from __future__ import annotations

import glob
import os
import shutil
import subprocess
import sys
import unicodedata
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("RAYON_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import pytest  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
NATIVE = REPO / "native"
sys.path.insert(0, str(REPO / "scripts"))


def _find_compiler():
    cands = []
    if os.environ.get("CC"):
        cands.append(os.environ["CC"].split()[0])
    cands += ["gcc", "clang", "cc"]
    for c in cands:
        p = shutil.which(c)
        if p:
            return p
    home = Path.home()
    for pat in ("miniforge3/envs/*/Library/mingw-w64/bin/gcc.exe", "miniforge3/Library/mingw-w64/bin/gcc.exe"):
        hits = sorted(glob.glob(str(home / pat)))
        if hits:
            return hits[0]
    return None


def _model_dir():
    env = os.environ.get("TAURUS_BPE_MODEL_DIR")
    d = Path(env) if env else REPO / "state" / "compressed" / "Qwen4-35B-A3B-E8-IQHQ"
    return d if (d / "tiktoken.model").is_file() else None


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    cc = _find_compiler()
    if cc is None:
        pytest.skip("no C compiler found (looked for $CC, gcc, clang, cc, miniforge mingw gcc)")
    model = _model_dir()
    if model is None:
        pytest.skip("Qwen4 model dir with tiktoken.model not found (set TAURUS_BPE_MODEL_DIR)")
    pytest.importorskip("tiktoken", reason="tiktoken (the reference tokenizer) is not installed")
    import bpe_parity as bp  # noqa: WPS433

    work = tmp_path_factory.mktemp("taurus_bpe")
    exe = work / ("taurus_bpe_cli.exe" if os.name == "nt" else "taurus_bpe_cli")
    cmd = [cc, "-O2", "-std=c11", "-Wall", "-Wextra", "-pedantic", str(NATIVE / "taurus_bpe.c"),
           str(NATIVE / "taurus_bpe_cli.c"), "-I", str(NATIVE), "-o", str(exe)]
    benv = dict(os.environ)
    benv["PATH"] = str(Path(cc).parent) + os.pathsep + benv.get("PATH", "")  # mingw needs its own bin dir (cc1, DLLs)
    p = subprocess.run(cmd, capture_output=True, text=True, env=benv)
    if p.returncode != 0:
        pytest.fail("build failed:\n" + p.stdout + p.stderr)
    return {"bp": bp, "exe": exe, "model": model, "work": work, "ref": bp.make_reference(model)}


@pytest.fixture(scope="module")
def corpus(env):
    # source chunks depend on the live tree (any string is valid parity input); the rest is seeded
    items = env["bp"].build_corpus(seed=7, target=4000, repo_root=REPO, intern_dir=None)
    assert len(items) >= 4000
    return items


def test_corpus_exact_id_parity(env, corpus):
    bp, ref = env["bp"], env["ref"]
    texts = [t for _, t in corpus]
    got = bp.cli_encode(env["exe"], env["model"], env["work"], texts, True, "main")
    bad = [(i, corpus[i][0]) for i, ids in enumerate(got) if list(ids) != ref.encode(texts[i], True)]
    assert not bad, f"{len(bad)}/{len(texts)} mismatches, first: {bad[:5]}"


def test_no_special_mode_parity(env, corpus):
    bp, ref = env["bp"], env["ref"]
    texts = [t for c, t in corpus if c in ("chat", "fuzz", "whitespace")]
    got = bp.cli_encode(env["exe"], env["model"], env["work"], texts, False, "nosp")
    bad = [i for i, ids in enumerate(got) if list(ids) != ref.encode(texts[i], False)]
    assert not bad, f"{len(bad)}/{len(texts)} mismatches, first indexes {bad[:5]}"


@pytest.mark.parametrize("skip", [False, True])
def test_decode_parity(env, corpus, skip):
    bp, ref = env["bp"], env["ref"]
    texts = [t for _, t in corpus][::3]
    ids = [ref.encode(t, True) for t in texts]
    got = bp.cli_decode(env["exe"], env["model"], env["work"], ids, skip, f"dec{int(skip)}")
    bad = [i for i, raw in enumerate(got) if bytes(raw) != ref.decode_bytes(ids[i], skip)]
    assert not bad, f"{len(bad)} decode mismatches, first indexes {bad[:5]}"


def test_codepoint_ranges_parity(env):
    """Every code point (in 4 contexts) over ASCII/Latin/marks/punct/CJK-start/emoji ranges."""
    bp, ref = env["bp"], env["ref"]
    texts = []
    for lo, hi in ((0x0, 0x37F), (0x2000, 0x206F), (0x2FF0, 0x303F), (0x1F300, 0x1F3FF), (0xE0000, 0xE0100)):
        texts += list(bp.single_codepoint_corpus(lo, hi))
    got = bp.cli_encode(env["exe"], env["model"], env["work"], texts, True, "cp")
    bad = [i for i, ids in enumerate(got) if list(ids) != ref.encode(texts[i], True)]
    assert not bad, f"{len(bad)}/{len(texts)} mismatches, first: {[texts[i] for i in bad[:5]]!r}"


def test_chat_template_specials(env):
    bp, ref = env["bp"], env["ref"]
    text = ("<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nhi <think>\n</think>"
            "<tool_call>\n{\"a\": 1}\n</tool_call><|endoftext|><|vision_start|><|image_pad|><|vision_end|>\n")
    (ids,) = bp.cli_encode(env["exe"], env["model"], env["work"], [text], True, "chat1")
    assert list(ids) == ref.encode(text, True)
    assert 248045 in ids and 248046 in ids and 248068 in ids  # im_start, im_end, <think>


def test_nfc_matches_unicodedata(env, corpus):
    """The (optional) NFC step equals Python's NFC on assigned code points."""
    bp = env["bp"]
    texts = []
    for cat, t in corpus:
        if cat not in ("multilingual", "fuzz"):
            continue
        if any(unicodedata.category(ch) == "Cn" for ch in t):
            continue  # unassigned in this interpreter's Unicode version
        texts += [t, unicodedata.normalize("NFD", t)]
    texts = texts[:3000]
    inp, out = env["work"] / "nfc_in.bin", env["work"] / "nfc_out.bin"
    bp.write_records_text(inp, texts)
    bp.run_cli(env["exe"], env["model"], ["nfc", str(inp), str(out)])
    got = bp.read_records_bytes(out)
    bad = [i for i, raw in enumerate(got) if bytes(raw) != unicodedata.normalize("NFC", texts[i]).encode("utf-8")]
    assert not bad, f"{len(bad)}/{len(texts)} NFC mismatches, first indexes {bad[:5]}"
