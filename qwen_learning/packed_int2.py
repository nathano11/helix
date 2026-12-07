"""Native packed 2-bit (int2) MLP quantization for HELIX.

A HELIX-native translation of the 61-byte 4-centroid function-space quantizer:
  - 2-bit codes (4 weights/byte),
  - VarPro head solve with exact per-column 4-centroid function-space
    optimization,
  - per-column 1-D functional scale polish,
  - honest, measured loss metrics; this format is explicitly LOSSY and never
    decision-invariant (the int8 combo-policy gate remains the invariant gate).

Payload format string "homonculus-int2-mlp-v1" is kept for byte compatibility
with existing artifacts; no homonculus package is imported.
"""
from __future__ import annotations

from typing import Any

import numpy as np

FORMAT_INT2_MLP = "homonculus-int2-mlp-v1"
_INT2_LEVELS = np.array([-1.5, -0.5, 0.5, 1.5], dtype=np.float64)


def predict_tanh_mlp(weights: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    """Forward pass for a 2-layer tanh MLP {encoder, bias, head, offset}."""
    h = np.tanh(np.asarray(x, dtype=np.float64) @ weights["encoder"] + weights["bias"])
    return h @ weights["head"] + weights["offset"]


def _pack_2bit_codes(codes: np.ndarray) -> bytes:
    flat = np.asarray(codes, dtype=np.uint8).ravel() & np.uint8(3)
    rem = flat.size & 3
    if rem:
        flat = np.concatenate([flat, np.zeros(4 - rem, dtype=np.uint8)])
    grouped = flat.reshape(-1, 4)
    packed = (
        grouped[:, 0]
        | (grouped[:, 1] << np.uint8(2))
        | (grouped[:, 2] << np.uint8(4))
        | (grouped[:, 3] << np.uint8(6))
    ).astype(np.uint8)
    return packed.tobytes()


def _unpack_2bit_codes(raw: bytes, shape: tuple[int, ...], levels: np.ndarray | None = None) -> np.ndarray:
    arr = np.frombuffer(raw, dtype=np.uint8)
    n_elem = int(np.prod(shape))
    out = np.empty(arr.size * 4, dtype=np.uint8)
    out[0::4] = arr & np.uint8(3)
    out[1::4] = (arr >> np.uint8(2)) & np.uint8(3)
    out[2::4] = (arr >> np.uint8(4)) & np.uint8(3)
    out[3::4] = (arr >> np.uint8(6)) & np.uint8(3)
    lv = _INT2_LEVELS if levels is None else np.asarray(levels, dtype=np.float64)
    return lv[out[:n_elem]].reshape(shape)


def _best_clip_scale_int2(vec: np.ndarray, levels: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    v = np.asarray(vec, dtype=np.float64)
    mx = float(np.max(np.abs(v)))
    lv = _INT2_LEVELS if levels is None else np.asarray(levels, dtype=np.float64)
    lv_max = max(1e-9, float(np.max(np.abs(lv))))
    if mx <= 1e-15:
        zero_idx = int(np.argmin(np.abs(lv)))
        return np.full(v.shape, zero_idx, dtype=np.uint8), 1.0
    best_err = float("inf")
    best_sc = mx / lv_max
    best_q = np.zeros(v.shape, dtype=np.uint8)
    for frac in np.linspace(0.30, 1.20, 29):
        sc = (mx / lv_max) * float(frac)
        diffs = np.abs(v[..., None] - lv * sc)
        q = np.argmin(diffs, axis=-1).astype(np.uint8)
        err = float(np.mean((lv[q] * sc - v) ** 2))
        if err < best_err:
            best_err = err
            best_sc = sc
            best_q = q
    return best_q, float(best_sc)


def dequantize_mlp_2bit(payload: dict[str, Any]) -> dict[str, np.ndarray]:
    """Exact dequantization from a packed int2 MLP payload back to float64 tensors."""
    if payload.get("format") != FORMAT_INT2_MLP:
        raise ValueError("unknown 2-bit quantized MLP format")
    out: dict[str, np.ndarray] = {}
    for key in ("encoder", "bias", "head", "offset"):
        spec = payload["tensors"][key]
        raw = bytes.fromhex(spec["q2_hex"])
        shape = tuple(spec["shape"])
        cb = spec.get("codebook")
        if cb is not None and isinstance(cb[0], list):
            raw_arr = np.frombuffer(raw, dtype=np.uint8)
            codes = np.empty(raw_arr.size * 4, dtype=np.uint8)
            codes[0::4] = raw_arr & np.uint8(3)
            codes[1::4] = (raw_arr >> np.uint8(2)) & np.uint8(3)
            codes[2::4] = (raw_arr >> np.uint8(4)) & np.uint8(3)
            codes[3::4] = (raw_arr >> np.uint8(6)) & np.uint8(3)
            c2d = codes[: int(np.prod(shape))].reshape(shape)
            mat = np.zeros(shape, dtype=np.float64)
            for k in range(shape[1]):
                lv_k = np.asarray(cb[k], dtype=np.float64)
                mat[:, k] = lv_k[c2d[:, k]]
            out[key] = mat
        else:
            q = _unpack_2bit_codes(raw, shape, levels=np.asarray(cb, dtype=np.float64) if cb is not None else None)
            sc = spec["scale"]
            if isinstance(sc, list):
                out[key] = q * np.asarray(sc, dtype=np.float64)[None, :]
            else:
                out[key] = q * float(sc)
    return out


def quantize_mlp_2bit_calibrated(
    weights: dict[str, np.ndarray],
    x_calib: np.ndarray,
    y_calib: np.ndarray | None = None,
    *,
    ridge: float = 1e-6,
    polish_passes: int = 3,
) -> dict[str, Any]:
    """Packed 2-bit MLP with VarPro + exact 4-centroid function-space head solve.

    Returns a byte-compatible packed payload; this is a LOSSY export.
    """
    x = np.asarray(x_calib, dtype=np.float64)
    y = predict_tanh_mlp(weights, x) if y_calib is None else np.asarray(y_calib, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]

    levels = _INT2_LEVELS
    enc = np.asarray(weights["encoder"], dtype=np.float64)
    bias = np.asarray(weights["bias"], dtype=np.float64)
    d_in, h_dim = enc.shape
    d_out = y.shape[1]

    c_enc = np.zeros((d_in, h_dim), dtype=np.uint8)
    s_enc = np.ones(h_dim, dtype=np.float64)
    w_enc = np.zeros((d_in, h_dim), dtype=np.float64)
    for j in range(h_dim):
        qj, sj = _best_clip_scale_int2(enc[:, j], levels)
        c_enc[:, j] = qj
        s_enc[j] = sj
        w_enc[:, j] = levels[qj] * sj
    c_bias, s_bias = _best_clip_scale_int2(bias, levels)
    w_bias = levels[c_bias] * s_bias

    def _fit_head(w_e: np.ndarray, w_b: np.ndarray):
        h_q = np.tanh(x @ w_e + w_b)
        phi = np.hstack([h_q, np.ones((x.shape[0], 1), dtype=np.float64)])
        reg = max(ridge, 1e-4) * np.eye(h_dim + 1, dtype=np.float64)
        sol = np.linalg.solve(phi.T @ phi + reg, phi.T @ y)
        c_hd_l = np.zeros((h_dim, d_out), dtype=np.uint8)
        cb_hd_l: list[list[float]] = []
        w_hd_l = np.zeros((h_dim, d_out), dtype=np.float64)
        raw_offs = np.zeros(d_out, dtype=np.float64)
        ones_col = np.ones((x.shape[0], 1), dtype=np.float64)
        for k in range(d_out):
            yk_full = y[:, k]
            qk, sk = _best_clip_scale_int2(sol[:h_dim, k], levels)
            cb_k = levels * sk
            off_k = float(sol[h_dim, k])

            def _solve_centroids_and_off(codes_k: np.ndarray):
                basis = np.zeros((x.shape[0], 5), dtype=np.float64)
                for m_i in range(4):
                    mask_m = codes_k == m_i
                    if np.any(mask_m):
                        basis[:, m_i] = np.sum(h_q[:, mask_m], axis=1)
                basis[:, 4] = ones_col[:, 0]
                gram = basis.T @ basis + 1e-7 * np.eye(5, dtype=np.float64)
                s5 = np.linalg.solve(gram, basis.T @ yk_full)
                return s5[:4], float(s5[4])

            cb_k, off_k = _solve_centroids_and_off(qk)
            res_k = h_q @ cb_k[qk] + off_k - yk_full
            best_sse = float(np.dot(res_k, res_k))
            for _ in range(3):
                changed = False
                for hi in range(h_dim):
                    cur_c = int(qk[hi])
                    col_h = h_q[:, hi]
                    best_c = cur_c
                    for cand in range(4):
                        if cand == cur_c:
                            continue
                        delta = cb_k[cand] - cb_k[cur_c]
                        cr = res_k + delta * col_h
                        csse = float(np.dot(cr, cr))
                        if csse < best_sse - 1e-14:
                            best_sse = csse
                            best_c = cand
                    if best_c != cur_c:
                        res_k = res_k + (cb_k[best_c] - cb_k[cur_c]) * col_h
                        qk[hi] = best_c
                        changed = True
                ncb, noff = _solve_centroids_and_off(qk)
                nres = h_q @ ncb[qk] + noff - yk_full
                nsse = float(np.dot(nres, nres))
                if nsse <= best_sse + 1e-14:
                    cb_k = ncb
                    off_k = noff
                    res_k = nres
                    best_sse = nsse
                if not changed:
                    break
            c_hd_l[:, k] = qk
            cb_hd_l.append([float(v) for v in cb_k.tolist()])
            w_hd_l[:, k] = cb_k[qk]
            raw_offs[k] = off_k
        c_off_l, s_off_l = _best_clip_scale_int2(raw_offs, levels)
        w_off_l = levels[c_off_l] * s_off_l
        mse_all = float(np.mean((h_q @ w_hd_l + w_off_l - y) ** 2))
        return mse_all, w_hd_l, c_hd_l, cb_hd_l, c_off_l, float(s_off_l), w_off_l

    best_mse, w_head, c_head, cb_head, c_off, s_off, w_off = _fit_head(w_enc, w_bias)
    scale_mults = (0.65, 0.80, 0.90, 0.95, 1.05, 1.12, 1.25, 1.50)
    inv_numel = 1.0 / (x.shape[0] * d_out)
    for _ in range(polish_passes):
        improved = False
        z = x @ w_enc + w_bias
        h = np.tanh(z)
        err = h @ w_head + w_off - y
        best_mse = float(np.vdot(err, err) * inv_numel)
        for j in range(h_dim):
            z_j = z[:, j]
            h_j = h[:, j]
            w_hj = w_head[j, :][None, :]
            for i in range(d_in):
                cur_c = int(c_enc[i, j])
                cur_w = float(w_enc[i, j])
                best_c = cur_c
                best_z_j = None
                best_h_j = None
                best_err = None
                x_i = x[:, i]
                for cand in range(4):
                    if cand == cur_c:
                        continue
                    cand_w = float(levels[cand] * s_enc[j])
                    z_try = z_j + (cand_w - cur_w) * x_i
                    h_try = np.tanh(z_try)
                    err_try = err + (h_try - h_j)[:, None] * w_hj
                    mse_try = float(np.vdot(err_try, err_try) * inv_numel)
                    if mse_try < best_mse - 1e-14:
                        best_mse = mse_try
                        best_c = cand
                        best_z_j = z_try
                        best_h_j = h_try
                        best_err = err_try
                        improved = True
                if best_c != cur_c:
                    c_enc[i, j] = best_c
                    w_enc[i, j] = levels[best_c] * s_enc[j]
                    z[:, j] = best_z_j
                    h[:, j] = best_h_j
                    z_j = z[:, j]
                    h_j = h[:, j]
                    err = best_err
            base_sj = float(s_enc[j])
            best_sj = base_sj
            lv_col = levels[c_enc[:, j]]
            x_lv_col = x @ lv_col
            best_z_j = None
            best_h_j = None
            best_err = None
            for mult in scale_mults:
                cand_sj = base_sj * mult
                z_try = z_j + (cand_sj - base_sj) * x_lv_col
                h_try = np.tanh(z_try)
                err_try = err + (h_try - h_j)[:, None] * w_hj
                mse_try = float(np.vdot(err_try, err_try) * inv_numel)
                if mse_try < best_mse - 1e-14:
                    best_mse = mse_try
                    best_sj = cand_sj
                    best_z_j = z_try
                    best_h_j = h_try
                    best_err = err_try
                    improved = True
            if best_sj != base_sj:
                s_enc[j] = best_sj
                w_enc[:, j] = lv_col * best_sj
                z[:, j] = best_z_j
                h[:, j] = best_h_j
                z_j = z[:, j]
                h_j = h[:, j]
                err = best_err
            cur_b = int(c_bias[j])
            cur_bw = float(w_bias[j])
            best_b = cur_b
            best_z_j = None
            best_h_j = None
            best_err = None
            for cand in range(4):
                if cand == cur_b:
                    continue
                cand_bw = float(levels[cand] * s_bias)
                z_try = z_j + (cand_bw - cur_bw)
                h_try = np.tanh(z_try)
                err_try = err + (h_try - h_j)[:, None] * w_hj
                mse_try = float(np.vdot(err_try, err_try) * inv_numel)
                if mse_try < best_mse - 1e-14:
                    best_mse = mse_try
                    best_b = cand
                    best_z_j = z_try
                    best_h_j = h_try
                    best_err = err_try
                    improved = True
            if best_b != cur_b:
                c_bias[j] = best_b
                w_bias[j] = levels[best_b] * s_bias
                z[:, j] = best_z_j
                h[:, j] = best_h_j
                err = best_err
        base_sb = float(s_bias)
        best_sb = base_sb
        lv_b = levels[c_bias]
        xw = z - w_bias
        for mult in scale_mults:
            cand_sb = base_sb * mult
            w_bias_try = lv_b * cand_sb
            h_try = np.tanh(xw + w_bias_try)
            err_try = h_try @ w_head + w_off - y
            mse_try = float(np.vdot(err_try, err_try) * inv_numel)
            if mse_try < best_mse - 1e-14:
                best_mse = mse_try
                best_sb = cand_sb
                improved = True
        s_bias = best_sb
        w_bias = lv_b * best_sb
        best_mse, w_head, c_head, cb_head, c_off, s_off, w_off = _fit_head(w_enc, w_bias)
        if not improved:
            break

    p_enc = _pack_2bit_codes(c_enc)
    p_bias = _pack_2bit_codes(c_bias)
    p_head = _pack_2bit_codes(c_head)
    p_off = _pack_2bit_codes(c_off)
    return {
        "format": FORMAT_INT2_MLP,
        "tensors": {
            "encoder": {"shape": [d_in, h_dim], "scale": [float(s) for s in s_enc.tolist()], "q2_hex": p_enc.hex()},
            "bias": {"shape": [h_dim], "scale": float(s_bias), "q2_hex": p_bias.hex()},
            "head": {"shape": [h_dim, d_out], "scale": [1.0] * d_out, "codebook": cb_head, "q2_hex": p_head.hex()},
            "offset": {"shape": [d_out], "scale": float(s_off), "q2_hex": p_off.hex()},
        },
        "weight_bytes_int2": len(p_enc) + len(p_bias) + len(p_head) + len(p_off),
    }


def quantize_mlp_weights_int2(
    weights: dict[str, np.ndarray],
    x_calib: np.ndarray,
    y_calib: np.ndarray | None = None,
    *,
    polish_passes: int = 3,
) -> dict[str, Any]:
    """Packed int2 MLP export with measured calibration metrics and honest loss flags."""
    x = np.asarray(x_calib, dtype=np.float64)
    payload = quantize_mlp_2bit_calibrated(weights, x, y_calib, polish_passes=polish_passes)
    w_hat = dequantize_mlp_2bit(payload)
    y_true = predict_tanh_mlp(weights, x) if y_calib is None else np.asarray(y_calib, dtype=np.float64)
    if y_true.ndim == 1:
        y_true = y_true[:, None]
    pred = predict_tanh_mlp(w_hat, x)
    err = pred - y_true
    var = float(np.var(y_true))
    mse = float(np.mean(err ** 2))
    nmse = mse / var if var > 0 else mse
    f64_bytes = int(sum(np.asarray(v).nbytes for v in weights.values()))
    q_bytes = int(payload["weight_bytes_int2"])
    return {
        "payload": payload,
        "weight_bytes_int2": q_bytes,
        "weight_bytes_f64": f64_bytes,
        "compression_vs_f64": round(f64_bytes / max(1, q_bytes), 3),
        "calibration_mse": mse,
        "calibration_nmse": nmse,
        "calibration_r2": 1.0 - nmse,
        "lossy": True,
        "decision_invariant": False,
    }
