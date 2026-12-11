"""Exact "factored" decode of the 65,536-entry E8 2-bit Voronoi codebook with SMEM-sized tables.  NumPy only; NOT wired into the runtime.

Background (audit sections 0e-0g): the LUT GEMV kernels are gather-bound -- a 65,536 x 8 byte table (512 KiB) does not fit in an SM's
shared memory, and GB10 measurements (G8) show the same kernel runs 1.6-2.7x faster when the table is <= 32 KiB.  The question studied
here: can the *same* decode (code -> 8 half-unit int8 coordinates) be reproduced EXACTLY from tables of <= ~48 KiB plus a few integer ops,
if the 16-bit code values are renumbered by a fixed bijection (applied once to the stored codes)?

Result of this study (all claims are proven by exhaustion over the 65,536 codes in ``tests/test_e8_factored_decode.py``):

* **Block-product (biclique) factorisation -- works, exactly, with unchanged 16-bit codes.**  Split the 8 coordinates into halves
  ``(c0..c3 | c4..c7)``.  Only 1,004 distinct 4-vectors occur in either half, and the 1,004 left halves fall into **158 groups** with
  *identical sets of compatible right halves*.  The codebook is therefore exactly a disjoint union of 158 product blocks
  ``A_g x P_g``.  Renumber the codes block by block (binary-splitting ``A_g`` into power-of-two runs so no division is needed)::

      code -> block b (window table + one compare) -> r = code - start[b] -> i_a = r & (2^lg - 1), j = r >> lg
           -> left = Ha[a0[b] + i_a],  right = Hb[ Plist[poff[b] + j] ]        (two int8x4 words == the two dp4a operands)

  Tables: Ha and Hb (4 KiB each), Plist (14,314 x uint16), 8-byte block descriptors, a small window table -- see ``FactoredE8Tables.smem_bytes``.
* The 8 coordinates also split nowhere else as well (all 35 4+4 splits give product-exact decompositions, but the contiguous split has the
  fewest groups: 2,993 group pairs versus 8,162-51,919 for the others), see ``split_quality``.
* Sign folding (class / sign-pattern tables) is exact but needs 60-95 KiB or extra code bits (``class_sign_stats``); an ALU-only integer
  decode is exact in principle but costs tens of instructions (not implemented here; estimates are in the audit).

API: ``reference_half_units``, ``build_tables``, ``decode``, ``renumber``, ``verify_exact``, ``class_sign_stats``, ``cell_structure_stats``,
``carry_structure``, ``split_quality``, ``padded_encoding_costs``, ``load_real_codes``.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# prime-spaced tie-break perturbation of the live kernels (blackwell_triton_kernels._triton_e8_voronoi_snap_inline)
VORONOI_TIE_EPS = np.array([1.1e-5, 2.3e-5, 3.7e-5, 5.3e-5, 7.1e-5, 8.9e-5, 10.7e-5, 13.1e-5], dtype=np.float64)
N_CODES = 65536
#: sha256 of ``reference_half_units().tobytes()`` (65,536 x 8 int8, C order) -- an independent oracle for tests.
REFERENCE_SHA256 = "f7f406e2d1affc1edf8151f67b75f965024fe47d82d730e5b1901e04622e5c99"


# ----------------------------------------------------------------------------------------------------------------------
# reference decode (float64 transcription of the live Voronoi snap)
# ----------------------------------------------------------------------------------------------------------------------
def _d8_snap(x: np.ndarray) -> np.ndarray:
    f = np.floor(x + 0.5)
    diff = x - f
    par = (f.astype(np.int64).sum(axis=1) & 1) != 0
    worst = np.argmax(np.abs(diff), axis=1)
    step = np.where(diff >= 0.0, 1.0, -1.0)
    out = f.copy()
    r = np.nonzero(par)[0]
    out[r, worst[r]] += step[r, worst[r]]
    return out


def reference_half_units() -> np.ndarray:
    """(65536, 8) int8 table of ``2 * c`` where ``c = z - 4 * Phi_E8((z + eps) / 4)``, ``z = k @ G`` (shift 0).

    Same algorithm as ``_triton_e8_voronoi_snap_inline`` / the repo's NumPy reference, in float64.  Coordinates are half-integers in
    [-4, 4], so ``2c`` is an int8 in [-8, 8]; the runtime adds its per-expert shift separately.
    """
    codes = np.arange(N_CODES)
    k = ((codes[:, None] >> (2 * np.arange(8))[None, :]) & 3).astype(np.float64)
    z = np.empty_like(k)
    z[:, 0] = 2.0 * k[:, 0] - k[:, 1]
    for i in range(1, 6):
        z[:, i] = k[:, i] - k[:, i + 1]
    z[:, 6] = k[:, 6]
    z = z + 0.5 * k[:, 7:8]
    q = (z + VORONOI_TIE_EPS[None, :]) * 0.25
    c0 = _d8_snap(q)
    c1 = _d8_snap(q - 0.5) + 0.5
    d0 = ((q - c0) ** 2).sum(axis=1)
    d1 = ((q - c1) ** 2).sum(axis=1)
    c = np.where((d0 <= d1)[:, None], c0, c1)
    half = np.round((z - 4.0 * c) * 2.0)
    return half.astype(np.int8)


# ----------------------------------------------------------------------------------------------------------------------
# block-product (biclique) factorisation
# ----------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class FactoredE8Tables:
    """Everything a kernel needs (``smem_arrays``) plus the renumbering permutation (``perm``, host side only)."""

    window_shift: int           # log2 of the window size W of the block-search table
    tail_start: int             # codes >= tail_start use the direct per-code table
    ha: np.ndarray              # (na, 4) int8   left halves, grouped so every power-of-two run is contiguous
    hb: np.ndarray              # (nb, 4) int8   right halves
    plist: np.ndarray           # (sum |P_g|,) uint16 indices into hb
    desc: np.ndarray            # (nblk,) uint64: start(16) | a0(10) | lg(3) | poff(15)   (bit offsets 0/16/26/29)
    win: np.ndarray             # (n_windows + tail,) uint16: blk0 (9 bits) | off << 9
    perm: np.ndarray            # (65536,) uint16  old code -> new code
    n_groups: int
    n_pieces: int

    @property
    def smem_arrays(self) -> dict[str, np.ndarray]:
        return {"ha": self.ha, "hb": self.hb, "plist": self.plist, "desc": self.desc, "win": self.win}

    def smem_bytes(self, plist_bits: int = 16) -> int:
        """Bytes of shared memory.  ``plist_bits=10`` models the bit-packed variant (indices < 1024)."""
        total = 0
        for name, arr in self.smem_arrays.items():
            total += (arr.size * plist_bits + 7) // 8 if name == "plist" else arr.nbytes
        return int(total)


def _pack_desc(start: int, a0: int, lg: int, poff: int) -> int:
    assert 0 <= start < 1 << 16 and 0 <= a0 < 1 << 10 and 0 <= lg < 1 << 3 and 0 <= poff < 1 << 15
    return start | (a0 << 16) | (lg << 26) | (poff << 29)


def build_tables(lut_half: np.ndarray | None = None, window_shift: int = 5) -> FactoredE8Tables:
    """Build the factored decode tables and the renumbering permutation from the (65536, 8) int8 half-unit table."""
    lut = reference_half_units() if lut_half is None else np.asarray(lut_half, dtype=np.int8)
    assert lut.shape == (N_CODES, 8)
    a_vecs, a_inv = np.unique(lut[:, :4], axis=0, return_inverse=True)
    b_vecs, b_inv = np.unique(lut[:, 4:], axis=0, return_inverse=True)
    a_inv = a_inv.reshape(-1)
    b_inv = b_inv.reshape(-1)
    na, nb = len(a_vecs), len(b_vecs)
    inc = np.zeros((na, nb), dtype=bool)
    inc[a_inv, b_inv] = True
    _, gid = np.unique(np.packbits(inc, axis=1), axis=0, return_inverse=True)
    gid = gid.reshape(-1)
    n_groups = int(gid.max()) + 1
    # left halves reordered so every group is a contiguous run
    order = np.lexsort((np.arange(na), gid))
    new_a_pos = np.empty(na, dtype=np.int64)
    new_a_pos[order] = np.arange(na)
    ha = a_vecs[order]
    g_sorted = gid[order]
    run_start = np.searchsorted(g_sorted, np.arange(n_groups))
    run_len = np.bincount(gid, minlength=n_groups)
    # partner lists and rank of b inside each list
    plist_parts, poff = [], np.zeros(n_groups, dtype=np.int64)
    rank_b = np.zeros((n_groups, nb), dtype=np.int64)
    off = 0
    for g in range(n_groups):
        rep = order[run_start[g]]
        members = np.nonzero(inc[rep])[0]
        poff[g] = off
        plist_parts.append(members.astype(np.uint16))
        rank_b[g, members] = np.arange(len(members))
        off += len(members)
    plist = np.concatenate(plist_parts)
    n_p = np.array([len(p) for p in plist_parts])
    # power-of-two pieces of every a-run (descending), blocks = piece x partner list
    pieces = []  # (size, group, a0, lg, offset_in_run)
    for g in range(n_groups):
        pos, rem = 0, int(run_len[g])
        for lg in range(rem.bit_length() - 1, -1, -1):
            if rem >> lg & 1:
                pieces.append((int(n_p[g]) << lg, g, int(run_start[g]) + pos, lg, pos))
                pos += 1 << lg
    pieces.sort(key=lambda p: (-p[0], p[1], p[2]))
    n_pieces = len(pieces)
    assert n_pieces < 512
    starts = np.zeros(n_pieces + 1, dtype=np.int64)
    starts[1:] = np.cumsum([p[0] for p in pieces])
    assert starts[-1] == N_CODES
    desc = np.array([_pack_desc(int(starts[i]), p[2], p[3], int(poff[p[1]])) for i, p in enumerate(pieces)], dtype=np.uint64)
    # renumbering: old code -> new code
    piece_of_a = np.empty(na, dtype=np.int64)       # indexed by new a position
    for bi, (_, g, a0, lg, _) in enumerate(pieces):
        piece_of_a[a0:a0 + (1 << lg)] = bi
    blk = piece_of_a[new_a_pos[a_inv]]
    p_start = starts[:-1]
    a0_arr = np.array([p[2] for p in pieces])
    lg_arr = np.array([p[3] for p in pieces])
    i_a = new_a_pos[a_inv] - a0_arr[blk]
    j = rank_b[gid[a_inv], b_inv]
    perm = (p_start[blk] + (j << lg_arr[blk]) + i_a).astype(np.uint16)
    # window table: main region windows (<= 1 boundary each) + per-code tail
    w = 1 << window_shift
    sizes = np.diff(starts)
    first_small = next((i for i, s in enumerate(sizes) if s < w), n_pieces)
    tail_start = int(starts[first_small]) // w * w
    n_main = tail_start // w
    code_blk = np.repeat(np.arange(n_pieces), sizes)          # block of every new code
    win = np.zeros(n_main + (N_CODES - tail_start), dtype=np.uint16)
    for wi in range(n_main):
        lo = wi * w
        blk0 = int(code_blk[lo])
        offs = np.nonzero(code_blk[lo:lo + w] != blk0)[0]
        assert len(offs) == 0 or (code_blk[lo + offs[0]:lo + w] == blk0 + 1).all()
        win[wi] = blk0 | ((int(offs[0]) if len(offs) else w) << 9)
    win[n_main:] = code_blk[tail_start:].astype(np.uint16) | (w << 9)
    assert int(win.max()) < 1 << 16
    return FactoredE8Tables(window_shift=window_shift, tail_start=tail_start, ha=ha, hb=b_vecs, plist=plist, desc=desc, win=win,
                            perm=perm, n_groups=n_groups, n_pieces=n_pieces)


def decode(t: FactoredE8Tables, new_codes: np.ndarray) -> np.ndarray:
    """Table-driven decode of RENUMBERED codes -> (..., 8) int8 half-unit coordinates.  Uses only ``t.smem_arrays`` and integer ops."""
    c = np.asarray(new_codes).astype(np.int64)
    shape = c.shape
    c = c.reshape(-1)
    w = 1 << t.window_shift
    n_main = t.tail_start >> t.window_shift
    idx = np.where(c < t.tail_start, c >> t.window_shift, n_main + c - t.tail_start)
    e = t.win[idx].astype(np.int64)
    blk = (e & 511) + ((c & (w - 1)) >= (e >> 9))
    d = t.desc[blk].astype(np.uint64)
    start = (d & np.uint64(0xFFFF)).astype(np.int64)
    a0 = ((d >> np.uint64(16)) & np.uint64(0x3FF)).astype(np.int64)
    lg = ((d >> np.uint64(26)) & np.uint64(0x7)).astype(np.int64)
    poff = ((d >> np.uint64(29)) & np.uint64(0x7FFF)).astype(np.int64)
    r = c - start
    i_a = r & ((1 << lg) - 1)
    j = r >> lg
    ib = t.plist[poff + j].astype(np.int64)
    out = np.concatenate([t.ha[a0 + i_a], t.hb[ib]], axis=1)
    return out.reshape(*shape, 8)


def renumber(t: FactoredE8Tables, old_codes: np.ndarray) -> np.ndarray:
    """Apply the offline bijection to stored codes (uint16 in, uint16 out)."""
    return t.perm[np.asarray(old_codes).astype(np.uint16)]


def verify_exact(t: FactoredE8Tables, lut_half: np.ndarray | None = None) -> dict:
    """Exhaustive proof over all 65,536 codes: ``perm`` is a bijection and ``decode(perm[c]) == lut[c]`` bit for bit."""
    lut = reference_half_units() if lut_half is None else np.asarray(lut_half, dtype=np.int8)
    is_bij = bool(np.array_equal(np.sort(t.perm), np.arange(N_CODES, dtype=np.uint16)))
    dec = decode(t, t.perm)
    return {"bijection": is_bij, "exact_all_65536": bool(np.array_equal(dec, lut)), "mismatches": int((dec != lut).any(axis=1).sum())}


# ----------------------------------------------------------------------------------------------------------------------
# structure studies (numbers quoted in the audit)
# ----------------------------------------------------------------------------------------------------------------------
def split_quality(lut_half: np.ndarray | None = None, splits: list[tuple[int, ...]] | None = None) -> list[dict]:
    """For 4+4 coordinate splits: left/right half-vector counts, row/column group counts and the number of non-empty group pairs
    (``edges``).  ``product_exact`` is True when every group pair is either empty or fully populated (always true by construction of
    the groups; reported as a sanity check)."""
    lut = reference_half_units() if lut_half is None else np.asarray(lut_half, dtype=np.int8)
    out = []
    for split in (splits or [s for s in itertools.combinations(range(8), 4) if 0 in s]):
        other = tuple(i for i in range(8) if i not in split)
        a_vecs, ai = np.unique(lut[:, list(split)], axis=0, return_inverse=True)
        b_vecs, bi = np.unique(lut[:, list(other)], axis=0, return_inverse=True)
        ai, bi = ai.reshape(-1), bi.reshape(-1)
        inc = np.zeros((len(a_vecs), len(b_vecs)), dtype=bool)
        inc[ai, bi] = True
        _, rg = np.unique(np.packbits(inc, axis=1), axis=0, return_inverse=True)
        _, cg = np.unique(np.packbits(inc.T, axis=1), axis=0, return_inverse=True)
        rg, cg = rg.reshape(-1), cg.reshape(-1)
        cnt = np.zeros((rg.max() + 1, cg.max() + 1), dtype=np.int64)
        np.add.at(cnt, (rg[ai], cg[bi]), 1)
        rs, cs = np.bincount(rg), np.bincount(cg)
        full = np.outer(rs, cs)
        out.append({"split": split, "left_vectors": len(a_vecs), "right_vectors": len(b_vecs), "row_groups": int(rg.max()) + 1,
                    "col_groups": int(cg.max()) + 1, "edges": int((cnt > 0).sum()), "product_exact": bool(((cnt == 0) | (cnt == full)).all())})
    out.sort(key=lambda d: d["edges"])
    return out


def class_sign_stats(lut_half: np.ndarray | None = None) -> dict:
    """Sign-folding study: classes of equal |c| vector, sign-pattern sets, padding costs of class-major renumbering."""
    lut = reference_half_units() if lut_half is None else np.asarray(lut_half, dtype=np.int8)
    mags = np.abs(lut)
    cls: dict[tuple, list[int]] = {}
    for i, m in enumerate(map(tuple, mags.tolist())):
        cls.setdefault(m, []).append(i)
    sizes = np.array([len(v) for v in cls.values()])
    sign_sets: dict[tuple, int] = {}
    for m, idx in cls.items():
        pats = sorted({int(sum(1 << j for j in range(8) if lut[i, j] < 0)) for i in idx})
        sign_sets.setdefault(tuple(pats), 0)
        sign_sets[tuple(pats)] += 1
    pow2 = int(sum(s for s in sizes if s & (s - 1) == 0))
    res = {
        "coset_bit_is_k7_lsb": bool((((lut[:, 0] & 1) != 0) == (((np.arange(N_CODES) >> 14) & 1) == 1)).all()),
        "classes": len(cls), "sorted_magnitude_classes": len({tuple(sorted(m)) for m in cls}), "max_class_size": int(sizes.max()),
        "points_in_power_of_two_classes": pow2, "distinct_sign_sets": len(sign_sets), "sign_set_entries": int(sum(len(k) for k in sign_sets)),
        "padded_slots": {g: int(np.sum(-(-sizes // g) * g)) for g in (4, 8, 16, 32)},
    }
    n_cls, n_set_entries = len(cls), res["sign_set_entries"]
    # window-8 class-major layout: T1 (4 B/window) + remainder items (4 B each) + magnitudes (4 B/class, 4 bit/coord) + sign sets (1 B/pattern)
    rem = int((sizes % 8).sum())
    res["class_major_w8_bytes"] = int((N_CODES - rem) // 8 * 4 + rem * 4 + n_cls * 4 + n_set_entries)
    res["padded_class_sign_bits_per_block"] = 12 + int(np.ceil(np.log2(res["max_class_size"] + 1)))
    return res


def carry_structure(lut_half: np.ndarray | None = None) -> dict:
    """Additive-decomposition study: ``z = k @ G`` is exactly additive in the two code bytes (``Z_lo[lo] + Z_hi[hi]``), and the decoded
    vector is ``z - 4 q`` with a nonlinear "carry" ``q``.  Reports how structured ``q`` is: number of distinct carries, and the number
    of distinct rows / columns of the 256 x 256 carry-id matrix for the (low byte | high byte) and (even | odd digit) splits.  Many
    distinct rows and columns = no low-rank structure to exploit (a low-rank q would have allowed ``c = Z_lo + Z_hi - 4 Q[f(lo), g(hi)]``)."""
    lut = reference_half_units() if lut_half is None else np.asarray(lut_half, dtype=np.int8)
    codes = np.arange(N_CODES)
    k = ((codes[:, None] >> (2 * np.arange(8))[None, :]) & 3).astype(np.int64)

    def z2(kk: np.ndarray) -> np.ndarray:              # 2 * z in integers
        z = np.zeros((len(kk), 8), dtype=np.int64)
        z[:, 0] = 4 * kk[:, 0] - 2 * kk[:, 1]
        for i in range(1, 6):
            z[:, i] = 2 * (kk[:, i] - kk[:, i + 1])
        z[:, 6] = 2 * kk[:, 6]
        return z + kk[:, 7:8]

    zz = z2(k)
    k_lo = k.copy()
    k_lo[:, 4:] = 0
    k_hi = k.copy()
    k_hi[:, :4] = 0
    additive = bool(np.array_equal(zz, z2(k_lo) + z2(k_hi)))
    q2 = (zz - lut.astype(np.int64)) // 4                # 2*q, exact integer division
    assert np.array_equal(q2 * 4, zz - lut)
    ids: dict[tuple, int] = {}
    qid = np.array([ids.setdefault(tuple(r), len(ids)) for r in q2.tolist()])
    out = {"z_additive_in_bytes": additive, "distinct_carries": len(ids), "carry_zero_fraction": float((q2 == 0).all(axis=1).mean())}
    for name, ucols in (("lo_hi_byte", [0, 1, 2, 3]), ("even_odd_digit", [0, 2, 4, 6])):
        vcols = [i for i in range(8) if i not in ucols]
        u = (k[:, ucols] << (2 * np.arange(4))[None, :]).sum(axis=1)
        v = (k[:, vcols] << (2 * np.arange(4))[None, :]).sum(axis=1)
        m = np.full((256, 256), -1, dtype=np.int64)
        m[u, v] = qid
        out[name] = {"distinct_rows": len({tuple(r) for r in m.tolist()}), "distinct_cols": len({tuple(r) for r in m.T.tolist()})}
    return out


def voronoi_relevant_vectors() -> np.ndarray:
    """The 2,400 Voronoi-relevant vectors of E8 (240 roots, 2,160 norm-4 vectors) in half units (``2p``)."""
    vs = []
    for i, j in itertools.combinations(range(8), 2):
        for si, sj in itertools.product((2, -2), repeat=2):
            v = [0] * 8
            v[i], v[j] = si, sj
            vs.append(v)
    for s in itertools.product((1, -1), repeat=8):
        if sum(s) % 4 == 0:
            vs.append(list(s))
    for i in range(8):
        for s in (4, -4):
            v = [0] * 8
            v[i] = s
            vs.append(v)
    for idx in itertools.combinations(range(8), 4):
        for s in itertools.product((2, -2), repeat=4):
            v = [0] * 8
            for a, b in zip(idx, s):
                v[a] = b
            vs.append(v)
    for i in range(8):
        for s in itertools.product((1, -1), repeat=8):
            v = list(s)
            v[i] *= 3
            if sum(v) % 4 == 0:
                vs.append(v)
    p = np.array(vs, dtype=np.int64)
    assert len(p) == 2400
    return p


def cell_structure_stats(lut_half: np.ndarray | None = None) -> dict:
    """C = {decoded vectors} is E8 inside the Voronoi cell of 4*E8 shifted by -eps: boundary points are kept iff <eps, p> < 0 for every
    active facet p.  Reports the interior / boundary split (the reason sign folding cannot use the full symmetry group)."""
    lut = reference_half_units() if lut_half is None else np.asarray(lut_half, dtype=np.int8)
    p = voronoi_relevant_vectors()
    h = lut.astype(np.int64)
    slack = 2 * (p * p).sum(axis=1)[None, :] - h @ p.T      # <x,p> <= 2|p|^2  (half units)
    active = slack == 0
    n_active = active.sum(axis=1)
    eps_ip = p.astype(np.float64) @ VORONOI_TIE_EPS
    rule_ok = bool(((~active) | (eps_ip[None, :] < 0)).all())
    return {"min_slack": int(slack.min()), "interior": int((n_active == 0).sum()), "boundary": int((n_active > 0).sum()),
            "active_facet_hist": {int(k): int(v) for k, v in zip(*np.unique(n_active, return_counts=True))}, "eps_rule_holds": rule_ok}


def padded_encoding_costs(lut_half: np.ndarray | None = None) -> dict:
    """Extra stored bits per 8-weight block of the *padded* alternatives (the exact scheme above needs none)."""
    st = class_sign_stats(lut_half)
    out = {"exact_block_product_extra_bits": 0, "class12_plus_sign_bits_per_block": st["padded_class_sign_bits_per_block"]}
    for g, slots in st["padded_slots"].items():
        out[f"class_major_chunk{g}_bits_per_block"] = int(np.ceil(np.log2(slots)))
    out["two_half_indices_bits_per_block"] = 20
    return {k: v for k, v in out.items()}


# ----------------------------------------------------------------------------------------------------------------------
# real codes (read-only)
# ----------------------------------------------------------------------------------------------------------------------
def load_real_codes(shard: str | Path, tensor: str, experts: slice | list[int] = slice(0, 1), max_codes: int | None = None) -> np.ndarray:
    """Read a ``cold_e8_codes`` U16 tensor [E, rows*bper] from a safetensors shard with a read-only memmap (no safetensors package)."""
    shard = Path(shard)
    with open(shard, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(n))
    meta = hdr[tensor]
    assert meta["dtype"] == "U16"
    e_total, per = meta["shape"]
    mm = np.memmap(shard, dtype=np.uint16, mode="r", offset=8 + n + meta["data_offsets"][0], shape=(e_total, per))
    sel = mm[experts]
    arr = np.array(sel, dtype=np.uint16).reshape(-1)
    return arr[:max_codes] if max_codes else arr


def reference_sha256() -> str:
    return hashlib.sha256(reference_half_units().tobytes()).hexdigest()
