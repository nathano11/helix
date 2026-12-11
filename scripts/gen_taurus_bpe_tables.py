#!/usr/bin/env python3
"""Generate native/taurus_bpe_tables.h: Unicode tables for the Taurus BPE tokenizer.

Usage:
  python scripts/gen_taurus_bpe_tables.py               write native/taurus_bpe_tables.h
  python scripts/gen_taurus_bpe_tables.py --out PATH    write to PATH instead
  python scripts/gen_taurus_bpe_tables.py --check       regenerate in memory; exit 1 if the file on disk differs
  python scripts/gen_taurus_bpe_tables.py --selftest    verify the tables (reference NFC + class table); exit 1 on mismatch

Stdlib only (unicodedata, argparse, sys; plus os, bisect, random for --selftest).
Output is deterministic (no timestamps), ASCII only, LF line endings.
"""

import argparse
import bisect
import os
import random
import sys
import unicodedata

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
DEFAULT_OUT = os.path.join(REPO_ROOT, "native", "taurus_bpe_tables.h")

UNI_MAX = 0x10FFFF
BLOCK_SHIFT = 8
BLOCK_SIZE = 1 << BLOCK_SHIFT          # 256
STAGE1_LEN = (UNI_MAX + 1) >> BLOCK_SHIFT  # 0x1100

CLS_OTHER = 0
CLS_L = 1
CLS_M = 2
CLS_N = 3
CLS_WS = 4

# Unicode White_Space property, hard-coded (do NOT use str.isspace).
WHITE_SPACE = (
    (0x0009, 0x000D),
    (0x0020, 0x0020),
    (0x0085, 0x0085),
    (0x00A0, 0x00A0),
    (0x1680, 0x1680),
    (0x2000, 0x200A),
    (0x2028, 0x2028),
    (0x2029, 0x2029),
    (0x202F, 0x202F),
    (0x205F, 0x205F),
    (0x3000, 0x3000),
)

HANGUL_SBASE = 0xAC00
HANGUL_LBASE = 0x1100
HANGUL_VBASE = 0x1161
HANGUL_TBASE = 0x11A7
HANGUL_LCOUNT = 19
HANGUL_VCOUNT = 21
HANGUL_TCOUNT = 28
HANGUL_NCOUNT = HANGUL_VCOUNT * HANGUL_TCOUNT      # 588
HANGUL_SCOUNT = HANGUL_LCOUNT * HANGUL_NCOUNT      # 11172
HANGUL_SYL_LAST = HANGUL_SBASE + HANGUL_SCOUNT - 1  # 0xD7A3

assert HANGUL_NCOUNT == 588 and HANGUL_SCOUNT == 11172


def is_hangul_syllable(cp):
    return HANGUL_SBASE <= cp <= HANGUL_SYL_LAST


def is_white_space(cp):
    for lo, hi in WHITE_SPACE:
        if lo <= cp <= hi:
            return True
    return False


def class_of(cp):
    """Direct pre-tokenizer class of a code point (the reference definition)."""
    if is_white_space(cp):
        return CLS_WS
    cat = unicodedata.category(chr(cp))
    first = cat[0]
    if first == "L":
        return CLS_L
    if first == "M":
        return CLS_M
    if first == "N":
        return CLS_N
    return CLS_OTHER  # Z*, P*, S*, C* (incl. Cn, Cs, Co), everything else


# ---------------------------------------------------------------- model builders

def build_class_tables():
    classes = bytearray(class_of(cp) for cp in range(UNI_MAX + 1))
    stage2 = []
    index = {}
    stage1 = []
    for b in range(STAGE1_LEN):
        blk = bytes(classes[b * BLOCK_SIZE:(b + 1) * BLOCK_SIZE])
        bid = index.get(blk)
        if bid is None:
            bid = len(stage2)
            index[blk] = bid
            stage2.append(blk)
        stage1.append(bid)
    assert len(stage2) <= 0xFFFF, "stage1 entries must fit uint16_t"
    return stage1, stage2


def build_ccc_ranges():
    ranges = []  # [lo, hi, ccc]
    for cp in range(UNI_MAX + 1):
        c = unicodedata.combining(chr(cp))
        if c == 0:
            continue
        if ranges and ranges[-1][2] == c and ranges[-1][1] == cp - 1:
            ranges[-1][1] = cp
        else:
            ranges.append([cp, cp, c])
    for lo, hi, c in ranges:
        assert 1 <= c <= 255
    return [tuple(r) for r in ranges]


def build_decomp():
    ents = []  # (cp, off, len)
    pool = []
    for cp in range(UNI_MAX + 1):
        if is_hangul_syllable(cp):
            continue
        ch = chr(cp)
        nfd = unicodedata.normalize("NFD", ch)
        if nfd == ch:
            continue
        seq = [ord(x) for x in nfd]
        assert len(seq) <= 255
        ents.append((cp, len(pool), len(seq)))
        pool.extend(seq)
    return ents, pool


def build_comp():
    ents = []  # (a, b, c)
    for cp in range(UNI_MAX + 1):
        if is_hangul_syllable(cp):
            continue
        dec = unicodedata.decomposition(chr(cp))
        if not dec or dec.startswith("<"):
            continue
        parts = dec.split()
        if len(parts) != 2:
            continue
        ch = chr(cp)
        if unicodedata.normalize("NFC", ch) != ch:
            continue  # composition exclusion
        ents.append((int(parts[0], 16), int(parts[1], 16), cp))
    ents.sort()
    for i in range(1, len(ents)):
        assert ents[i][:2] != ents[i - 1][:2], "duplicate composition pair"
    return ents


def build_model():
    stage1, stage2 = build_class_tables()
    decomp, decomp_pool = build_decomp()
    return {
        "unicode_version": unicodedata.unidata_version,
        "stage1": stage1,
        "stage2": stage2,
        "ccc": build_ccc_ranges(),
        "decomp": decomp,
        "decomp_pool": decomp_pool,
        "comp": build_comp(),
    }


# ---------------------------------------------------------------- rendering

def _rows(items, per_line):
    lines = []
    for i in range(0, len(items), per_line):
        lines.append("    " + ", ".join(items[i:i + per_line]) + ",")
    return lines


def render_header(m):
    ver = m["unicode_version"]
    out = []
    a = out.append
    a("/* GENERATED by scripts/gen_taurus_bpe_tables.py - do not edit */")
    a("/* Unicode version %s. Hangul syllables are algorithmic and not listed. */" % ver)
    a("#ifndef TAURUS_BPE_TABLES_H")
    a("#define TAURUS_BPE_TABLES_H")
    a("")
    a("#include <stdint.h>")
    a("")
    a('#define TAURUS_UNICODE_VERSION "%s"' % ver)
    a("")
    a("/* Pre-tokenizer character classes. */")
    a("#define TAURUS_CLS_OTHER 0")
    a("#define TAURUS_CLS_L 1")
    a("#define TAURUS_CLS_M 2")
    a("#define TAURUS_CLS_N 3")
    a("#define TAURUS_CLS_WS 4")
    a("")
    a("/* Hangul constants (algorithmic syllable composition/decomposition). */")
    a("#define TAURUS_HANGUL_SBASE 0xAC00")
    a("#define TAURUS_HANGUL_LBASE 0x1100")
    a("#define TAURUS_HANGUL_VBASE 0x1161")
    a("#define TAURUS_HANGUL_TBASE 0x11A7")
    a("#define TAURUS_HANGUL_LCOUNT 19")
    a("#define TAURUS_HANGUL_VCOUNT 21")
    a("#define TAURUS_HANGUL_TCOUNT 28")
    a("#define TAURUS_HANGUL_NCOUNT 588")
    a("#define TAURUS_HANGUL_SCOUNT 11172")
    a("")
    a("/* Two-stage class table: cp -> stage1[cp >> 8] -> stage2 block -> [cp & 255]. */")
    a("#define TAURUS_CLS_STAGE1_LEN 0x1100")
    a("#define TAURUS_CLS_STAGE2_BLOCKS %d" % len(m["stage2"]))
    a("static const uint16_t taurus_cls_stage1[0x1100] = {")
    out.extend(_rows([str(v) for v in m["stage1"]], 12))
    a("};")
    a("static const uint8_t taurus_cls_stage2[][256] = {")
    for blk in m["stage2"]:
        a("{")
        out.extend(_rows([str(v) for v in blk], 12))
        a("},")
    a("};")
    a("")
    a("/* Canonical combining class: nonzero ranges, sorted, non-overlapping. */")
    a("typedef struct { uint32_t lo, hi; uint8_t ccc; } taurus_ccc_range;")
    a("static const taurus_ccc_range taurus_ccc_ranges[] = {")
    out.extend(_rows(["{0x%04X, 0x%04X, %d}" % r for r in m["ccc"]], 4))
    a("};")
    a("static const uint32_t taurus_ccc_ranges_n = %d;" % len(m["ccc"]))
    a("")
    a("/* Full canonical decomposition (NFD), excluding Hangul syllables; sorted by cp. */")
    a("typedef struct { uint32_t cp; uint32_t off; uint8_t len; } taurus_decomp_ent;")
    a("static const taurus_decomp_ent taurus_decomp[] = {")
    out.extend(_rows(["{0x%04X, %d, %d}" % e for e in m["decomp"]], 4))
    a("};")
    a("static const uint32_t taurus_decomp_n = %d;" % len(m["decomp"]))
    a("static const uint32_t taurus_decomp_pool[] = {")
    out.extend(_rows(["0x%04X" % c for c in m["decomp_pool"]], 12))
    a("};")
    a("")
    a("/* Primary composition pairs (a, b) -> c, sorted by (a, b). */")
    a("typedef struct { uint32_t a, b, c; } taurus_comp_ent;")
    a("static const taurus_comp_ent taurus_comp[] = {")
    out.extend(_rows(["{0x%04X, 0x%04X, 0x%04X}" % e for e in m["comp"]], 4))
    a("};")
    a("static const uint32_t taurus_comp_n = %d;" % len(m["comp"]))
    a("")
    a("#endif /* TAURUS_BPE_TABLES_H */")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- reference NFC (uses only the model)

class RefNFC(object):
    def __init__(self, m):
        self.stage1 = m["stage1"]
        self.stage2 = m["stage2"]
        self.ccc_lo = [r[0] for r in m["ccc"]]
        self.ccc_hi = [r[1] for r in m["ccc"]]
        self.ccc_v = [r[2] for r in m["ccc"]]
        self.dec = {cp: (off, ln) for cp, off, ln in m["decomp"]}
        self.pool = m["decomp_pool"]
        self.comp = {(a, b): c for a, b, c in m["comp"]}

    def cls(self, cp):
        return self.stage2[self.stage1[cp >> BLOCK_SHIFT]][cp & (BLOCK_SIZE - 1)]

    def ccc(self, cp):
        i = bisect.bisect_right(self.ccc_lo, cp) - 1
        if i >= 0 and cp <= self.ccc_hi[i]:
            return self.ccc_v[i]
        return 0

    def decomp_cp(self, cp, out):
        if is_hangul_syllable(cp):
            s = cp - HANGUL_SBASE
            out.append(HANGUL_LBASE + s // HANGUL_NCOUNT)
            out.append(HANGUL_VBASE + (s % HANGUL_NCOUNT) // HANGUL_TCOUNT)
            t = HANGUL_TBASE + s % HANGUL_TCOUNT
            if t != HANGUL_TBASE:
                out.append(t)
            return
        e = self.dec.get(cp)
        if e is None:
            out.append(cp)
        else:
            off, ln = e
            out.extend(self.pool[off:off + ln])

    def reorder(self, seq):
        seq = list(seq)
        n = len(seq)
        i = 0
        while i < n:
            if self.ccc(seq[i]) == 0:
                i += 1
                continue
            j = i
            while j < n and self.ccc(seq[j]) != 0:
                j += 1
            seq[i:j] = sorted(seq[i:j], key=self.ccc)  # stable
            i = j
        return seq

    def pair(self, a, b):
        if HANGUL_LBASE <= a < HANGUL_LBASE + HANGUL_LCOUNT and \
                HANGUL_VBASE <= b < HANGUL_VBASE + HANGUL_VCOUNT:
            return HANGUL_SBASE + ((a - HANGUL_LBASE) * HANGUL_VCOUNT + (b - HANGUL_VBASE)) * HANGUL_TCOUNT
        if HANGUL_SBASE <= a <= HANGUL_SYL_LAST and (a - HANGUL_SBASE) % HANGUL_TCOUNT == 0 and \
                HANGUL_TBASE < b < HANGUL_TBASE + HANGUL_TCOUNT:
            return a + (b - HANGUL_TBASE)
        return self.comp.get((a, b))

    def nfc(self, s):
        seq = []
        for ch in s:
            self.decomp_cp(ord(ch), seq)
        seq = self.reorder(seq)
        n = len(seq)
        if n == 0:
            return ""
        starter_pos = 0
        starter = seq[0]
        last_class = self.ccc(starter)
        if last_class != 0:
            last_class = 256  # blocked: leading non-starter
        comp_pos = 1
        for dp in range(1, n):
            ch = seq[dp]
            cc = self.ccc(ch)
            composite = self.pair(starter, ch)
            if composite is not None and (last_class < cc or last_class == 0):
                seq[starter_pos] = composite
                starter = composite
            else:
                if cc == 0:
                    starter_pos = comp_pos
                    starter = ch
                last_class = cc
                seq[comp_pos] = ch
                comp_pos += 1
        return "".join(chr(c) for c in seq[:comp_pos])


# ---------------------------------------------------------------- self-test

class Tally(object):
    def __init__(self, name):
        self.name = name
        self.total = 0
        self.bad = 0
        self.first = []
        self.extra = 0


def cps_of(s):
    return " ".join("%04X" % ord(c) for c in s)


def run_case(t, s, ref, extra_pred=None):
    t.total += 1
    exp = unicodedata.normalize("NFC", s)
    got = ref.nfc(s)
    if extra_pred is not None and extra_pred(s, exp):
        t.extra += 1
    if got != exp:
        t.bad += 1
        if len(t.first) < 10:
            t.first.append((cps_of(s), cps_of(exp), cps_of(got)))


def structural_checks(m):
    problems = []
    prev_hi = -1
    for lo, hi, c in m["ccc"]:
        if not (lo <= hi and lo > prev_hi and c != 0):
            problems.append("ccc range bad: %04X..%04X %d" % (lo, hi, c))
        prev_hi = hi
    prev = -1
    for cp, off, ln in m["decomp"]:
        if cp <= prev:
            problems.append("decomp not sorted at %04X" % cp)
        prev = cp
        if off + ln > len(m["decomp_pool"]) or ln < 1:
            problems.append("decomp offset bad at %04X" % cp)
        if is_hangul_syllable(cp):
            problems.append("hangul syllable in decomp table %04X" % cp)
    dec_keys = set(cp for cp, _, _ in m["decomp"])
    for cp in m["decomp_pool"]:
        if cp in dec_keys:
            problems.append("decomp pool not fully decomposed: %04X" % cp)
    prev = None
    for a, b, c in m["comp"]:
        if prev is not None and (a, b) <= prev:
            problems.append("comp not sorted at %04X %04X" % (a, b))
        prev = (a, b)
    if len(m["stage1"]) != STAGE1_LEN:
        problems.append("stage1 length %d" % len(m["stage1"]))
    if any(v >= len(m["stage2"]) for v in m["stage1"]):
        problems.append("stage1 index out of range")
    return problems


def selftest(m):
    failed = False
    ref = RefNFC(m)

    problems = structural_checks(m)
    print("structural checks: %s (ccc_ranges=%d decomp=%d decomp_pool=%d comp=%d stage2_blocks=%d)" % (
        "OK" if not problems else "FAIL", len(m["ccc"]), len(m["decomp"]),
        len(m["decomp_pool"]), len(m["comp"]), len(m["stage2"])))
    for p in problems[:10]:
        print("  problem: " + p)
    if problems:
        failed = True

    # 1. class table: re-decode stage1/stage2 for ALL code points vs direct computation
    cls_bad = []
    cls_n = 0
    for cp in range(UNI_MAX + 1):
        cls_n += 1
        direct = class_of(cp)
        got = ref.cls(cp)
        if got != direct:
            cls_bad.append((cp, direct, got))
    print("class table re-decode vs direct class_of: code_points=%d mismatches=%d" % (cls_n, len(cls_bad)))
    for cp, d, g in cls_bad[:10]:
        print("  MISMATCH cp=%04X direct=%d table=%d" % (cp, d, g))
    if cls_bad:
        failed = True

    # 2. every single code point (surrogates excluded)
    t1 = Tally("single")
    for cp in range(UNI_MAX + 1):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        run_case(t1, chr(cp), ref)
    print_tally(t1)
    failed = failed or t1.bad > 0

    # 3. every composition pair, plus pair followed by a combining mark sample
    ccc_cps = [cp for lo, hi, _ in m["ccc"] for cp in range(lo, hi + 1)]
    firsts = {}
    for lo, hi, v in m["ccc"]:
        firsts.setdefault(v, lo)
    rng_marks = random.Random(4321)
    marks = sorted(set(list(firsts.values()) + rng_marks.sample(ccc_cps, min(64, len(ccc_cps)))))
    t2 = Tally("pairs")
    lookup_bad = []
    for a, b, c in m["comp"]:
        if ref.pair(a, b) != c:
            lookup_bad.append((a, b, c))
        run_case(t2, chr(a) + chr(b), ref)
        for mk in marks:
            run_case(t2, chr(a) + chr(b) + chr(mk), ref)
    print("composition table lookup (a,b)->c: pairs=%d mismatches=%d" % (len(m["comp"]), len(lookup_bad)))
    for a, b, c in lookup_bad[:10]:
        print("  MISMATCH lookup (%04X,%04X) expected %04X" % (a, b, c))
    if lookup_bad:
        failed = True
    print("composition marks sample: %d marks (first of each ccc value + 64 seeded from all ccc cps)" % len(marks))
    print_tally(t2)
    failed = failed or t2.bad > 0

    # 4. random strings, seeded
    pool_set = set()
    for cp, _, _ in m["decomp"]:
        pool_set.add(cp)
    pool_set.update(m["decomp_pool"])
    for a, b, c in m["comp"]:
        pool_set.update((a, b, c))
    pool_set.update(ccc_cps)
    pool_set.update(range(0x20, 0x7F))
    pool = sorted(pool_set)
    rng = random.Random(1234)
    t3 = Tally("random")
    for _ in range(200000):
        n = rng.randint(1, 12)
        chars = []
        for _ in range(n):
            if rng.random() < 0.15:
                kind = rng.randrange(4)
                if kind == 0:
                    cp = rng.randint(0x1100, 0x1112)   # L jamo
                elif kind == 1:
                    cp = rng.randint(0x1161, 0x1175)   # V jamo
                elif kind == 2:
                    cp = rng.randint(0x11A8, 0x11C2)   # T jamo
                else:
                    cp = rng.randint(HANGUL_SBASE, HANGUL_SYL_LAST)  # syllables
                chars.append(chr(cp))
            else:
                chars.append(chr(rng.choice(pool)))
        s = "".join(chars)
        run_case(t3, s, ref, extra_pred=lambda x, e: e != unicodedata.normalize("NFD", x))
    print("random strings: seed=1234 len=1..12 pool_size=%d (+15%% hangul) composed_by_NFC=%d" % (
        len(pool), t3.extra))
    print_tally(t3)
    failed = failed or t3.bad > 0

    print("RESULT: %s" % ("FAIL" if failed else "PASS"))
    return 1 if failed else 0


def print_tally(t):
    print("%s: checked=%d mismatches=%d" % (t.name, t.total, t.bad))
    for inp, exp, got in t.first:
        print("  MISMATCH [%s] input=[%s] expected=[%s] got=[%s]" % (t.name, inp, exp, got))


# ---------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description="Generate native/taurus_bpe_tables.h")
    ap.add_argument("--out", default=DEFAULT_OUT, help="output header path (default: native/taurus_bpe_tables.h)")
    ap.add_argument("--check", action="store_true",
                    help="regenerate in memory and compare with the file on disk; exit 1 if different")
    ap.add_argument("--selftest", action="store_true",
                    help="verify tables against unicodedata; exit 1 on mismatch")
    args = ap.parse_args(argv)

    model = build_model()

    if args.selftest:
        return selftest(model)

    text = render_header(model)
    data = text.encode("ascii")  # guarantees ASCII only

    if args.check:
        try:
            with open(args.out, "rb") as f:
                on_disk = f.read()
        except OSError as e:
            print("CHECK FAIL: cannot read %s: %s" % (args.out, e))
            return 1
        if on_disk != data:
            print("CHECK FAIL: %s differs from generated output (%d vs %d bytes)" % (
                args.out, len(on_disk), len(data)))
            return 1
        print("CHECK OK: %s is up to date (%d bytes)" % (args.out, len(data)))
        return 0

    parent = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(parent, exist_ok=True)
    with open(args.out, "wb") as f:  # binary: exact LF bytes
        f.write(data)
    print("WROTE %s (%d bytes)" % (args.out, len(data)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
