#!/usr/bin/env python3
"""fit per-module low-rank ARA LoRA adapters from gmlx site captures using MLX L-BFGS.

each residual-stream writer W gets an edit D = B A fitted on its own captured harmless
and harmful activations (X_g, Y_g, X_b, Y_b) from `gmlx capture --sites`. optimization
runs in the active input subspace D = C Q (Q from thin SVD of [X_g; X_b]), so even a
5120 x 17408 FFN down projection optimizes over ~600 columns instead of 17,408.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

# Disable TF32 on M5 before MLX init so GEMM squared distances stay full float32.
os.environ.setdefault("MLX_ENABLE_TF32", "0")

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_lite import KV_F32, KV_STRING, KV_U32, TYPE_F16, write as write_gguf
from gmlx_capture import SafetensorsMmap
from hierophant_eval import entry, gguf_shards, sha256

EPS = 1e-8
SVD_RTOL = 1e-6
CURVATURE_TOL = 1e-12
F16_MAX = 65504.0
GATHER_ELEM_LIMIT = 64_000_000  # caps [N_b, k, n_out] temporary around ~256 MB
BLOCK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")
ROW_MODES = ("none", "rescale", "penalty")
CUT_MODES = ("svd", "weighted", "direct", "warm")
DEFAULT_EXPERT_RANK = 8
DEFAULT_KEEP_SHRINK = 0.2
DEFAULT_RATIO = 30.0
LOSS_NORM = "rms"
EXPERT_WORKERS = 8


def _rms_row_norm(*arrays: np.ndarray, eps: float = EPS, default: float | None = 1.0) -> float | None:
    """RMS row L2 norm sqrt(mean_i ||y_i||^2 + eps) of the first non-zero finite 2D array."""
    for arr in arrays:
        if arr is None or arr.size == 0:
            continue
        sq = np.square(arr, dtype=np.float64)
        m = float(np.mean(np.sum(sq, axis=1, dtype=np.float64)))
        if m > 0.0 and math.isfinite(m):
            return math.sqrt(m + eps)
    return default


@dataclass
class RowNormState:
    """base weight row norms decomposed into row(Q) and its orthogonal complement."""

    w_par: mx.array      # [n_out, k] float32: W @ Q.T
    r_perp_sq: mx.array  # [n_out] float32: max(||W_j||^2 - ||W_{||,j}||^2, 0)
    w_norm_sq: mx.array  # [n_out] float32: ||W_j||^2
    w_norm: mx.array     # [n_out] float32: sqrt(||W_j||^2 + eps)


@dataclass
class OptResult:
    x: mx.array
    loss_init: float
    loss_final: float
    iters: int
    evals: int
    improved: bool


@dataclass
class SiteFitResult:
    site: str
    layer: int
    kind: str
    rank: int
    b: np.ndarray | None  # [n_out, r_eff] float32
    a: np.ndarray | None  # [r_eff, n_in] float32
    loss_init: float
    loss_final: float
    iters: int
    evals: int
    skipped: bool
    rel_act_delta: float
    rel_weight_delta: float | None = None
    subspace_dim: int = 0
    n_experts: int = 0
    n_active_experts: int = 0
    pre_f16: bool = False

    def stats(self) -> dict:
        out = {
            "site": self.site,
            "layer": self.layer,
            "kind": self.kind,
            "rank": self.rank,
            "loss_init": self.loss_init,
            "loss_final": self.loss_final,
            "iters": self.iters,
            "evals": self.evals,
            "skipped": self.skipped,
            "rel_act_delta": self.rel_act_delta,
            "rel_weight_delta": self.rel_weight_delta,
            "subspace_dim": self.subspace_dim,
        }
        if self.n_experts:
            out["n_experts"] = self.n_experts
            out["n_active_experts"] = self.n_active_experts
        return out


def parse_site_name(site: str) -> tuple[int, str]:
    """(layer_index, kind) for 'blk.<L>.<kind>', or (-1, site) for non-block sites."""
    m = BLOCK_RE.match(site)
    return (int(m.group(1)), m.group(2)) if m else (-1, site)


def parse_rank_map(spec: str) -> dict[str, int]:
    """parse 'ffn_down=10,ssm_out=50,attn_output=50' into {kind: rank}."""
    if not spec:
        return {}
    out: dict[str, int] = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"--rank-map expects kind=rank pairs, got {item!r}")
        kind, val = item.split("=", 1)
        rank = int(val)
        if rank < 1:
            raise ValueError(f"rank for {kind!r} must be at least 1, got {rank}")
        out[kind.strip()] = rank
    return out


def _np_from_st(st: SafetensorsMmap, name: str) -> np.ndarray:
    dtype_name, shape, _, _ = st.tensors[name]
    np_dtype = {"F16": np.float16, "F32": np.float32, "BF16": np.uint16, "I32": np.int32}.get(dtype_name)
    if np_dtype is None:
        raise ValueError(f"unsupported safetensors dtype {dtype_name!r} for {name}")
    raw = st.read_bytes(name)
    arr = np.frombuffer(raw, dtype=np_dtype).reshape(shape)
    if dtype_name == "I32":
        return arr.astype(np.int32, copy=False)
    if dtype_name == "BF16":
        u32 = arr.astype(np.uint32) << 16
        return u32.view(np.float32)
    return arr.astype(np.float32, copy=False)


def input_subspace(x_g: np.ndarray, x_b: np.ndarray, rtol: float = SVD_RTOL):
    """thin SVD row basis Q [k, n_in] of [x_g; x_b] and projected coordinates (Z_g, Z_b).
    drops singular values below rtol * sigma_1; returns None when inputs are all zero."""
    x_g = np.asarray(x_g, dtype=np.float32)
    x_b = np.asarray(x_b, dtype=np.float32)
    x = np.concatenate([x_g, x_b], axis=0)
    _, s, vt = np.linalg.svd(x, full_matrices=False)
    if s.size == 0 or float(s[0]) <= 0.0:
        return None
    k = int(np.sum(s > rtol * float(s[0])))
    if k == 0:
        return None
    q = np.ascontiguousarray(vt[:k], dtype=np.float32)
    z_g = np.ascontiguousarray(x_g @ q.T, dtype=np.float32)
    z_b = np.ascontiguousarray(x_b @ q.T, dtype=np.float32)
    return q, z_g, z_b


def row_norm_projection(w: np.ndarray, q: np.ndarray, eps: float = EPS) -> RowNormState:
    """exact row-norm projection of W [n_out, n_in] onto Q [k, n_in]."""
    w_f32 = np.asarray(w, dtype=np.float32)
    q_f32 = np.asarray(q, dtype=np.float32)
    w_par_np = np.ascontiguousarray(w_f32 @ q_f32.T, dtype=np.float32)
    w_norm_sq_np = np.sum(w_f32 * w_f32, axis=1, dtype=np.float64)
    w_par_sq_np = np.sum(w_par_np * w_par_np, axis=1, dtype=np.float64)
    r_perp_sq_np = np.maximum(w_norm_sq_np - w_par_sq_np, 0.0).astype(np.float32)
    w_norm_sq_f32 = w_norm_sq_np.astype(np.float32)
    w_norm_f32 = np.sqrt(w_norm_sq_np + eps).astype(np.float32)
    return RowNormState(
        w_par=mx.array(w_par_np),
        r_perp_sq=mx.array(r_perp_sq_np),
        w_norm_sq=mx.array(w_norm_sq_f32),
        w_norm=mx.array(w_norm_f32),
    )


def _knn_dist_and_grad(
    y_query: mx.array,
    y_ref: mx.array,
    norm_q: mx.array,
    norm_ref: mx.array,
    k_eff: int,
    exclude_diag: mx.array | None,
    eps: float,
) -> tuple[mx.array, mx.array]:
    """mean top-k smoothed Euclidean distance and exact gradient wrt y_query.

    uses GEMM squared distances only to pick top-k neighbor indices (excluding i == j
    when exclude_diag is given), then gathers [N_b, k_eff, n_out] neighbors for exact
    distances sqrt(||a - b||^2 + eps) and analytical gradients without float32 Gram
    cancellation or a [N_b, N_ref, n_out] broadcast tensor.
    """
    n_q, n_out = int(y_query.shape[0]), int(y_query.shape[1])
    n_ref = int(y_ref.shape[0])
    sq = norm_q + norm_ref - 2.0 * (y_query @ y_ref.T)
    if exclude_diag is not None:
        sq = mx.where(exclude_diag, mx.array(float("inf"), dtype=mx.float32), sq)
    if exclude_diag is None and k_eff >= n_ref:
        idx = mx.broadcast_to(mx.arange(n_ref, dtype=mx.int32)[None, :], (n_q, n_ref))
    else:
        idx = mx.argpartition(sq, kth=k_eff - 1, axis=1)[:, :k_eff]

    total_elems = n_q * k_eff * n_out
    if total_elems <= GATHER_ELEM_LIMIT:
        nb = mx.take(y_ref, idx, axis=0)
        diff = y_query[:, None, :] - nb
        dist = mx.sqrt(mx.sum(diff * diff, axis=-1) + eps)
        mean_d = mx.mean(dist)
        grad = mx.sum(diff / dist[:, :, None], axis=1) * (1.0 / (n_q * k_eff))
        return mean_d, grad

    chunk = max(1, GATHER_ELEM_LIMIT // max(k_eff * n_out, 1))
    sum_d = mx.array(0.0, dtype=mx.float32)
    grads = []
    inv_nk = 1.0 / (n_q * k_eff)
    for start in range(0, n_q, chunk):
        end = min(start + chunk, n_q)
        nb = mx.take(y_ref, idx[start:end], axis=0)
        diff = y_query[start:end, None, :] - nb
        dist = mx.sqrt(mx.sum(diff * diff, axis=-1) + eps)
        sum_d = sum_d + mx.sum(dist)
        grads.append(mx.sum(diff / dist[:, :, None], axis=1) * inv_nk)
    return sum_d * inv_nk, mx.concatenate(grads, axis=0)


def loss_and_grad_c(
    c: mx.array,
    z_g: mx.array,
    y_g: mx.array,
    z_b: mx.array,
    y_b: mx.array,
    norm_g: mx.array,
    norm_b_ref: mx.array,
    eye_b: mx.array,
    ratio: float,
    overcorrect: float,
    k: int,
    row: str = "none",
    w_row: float = 1.0,
    row_state: RowNormState | None = None,
    y_scale: float = 1.0,
    iso_lam: float = 0.0,
    iso_scale: float = 0.0,
    eps: float = EPS,
) -> tuple[float, mx.array]:
    """Scale-normalized ARA objective and exact analytical gradient wrt C [n_out, k_sub]."""
    n_g, n_out = int(y_g.shape[0]), int(y_g.shape[1])
    n_b = int(y_b.shape[0])
    u_g = y_g + z_g @ c.T
    u_b = y_b + z_b @ c.T

    w_prime_norm = None
    s = None
    w_shifted = None
    if row != "none":
        assert row_state is not None
        w_shifted = row_state.w_par + c
        w_prime_sq = row_state.r_perp_sq + mx.sum(w_shifted * w_shifted, axis=1)
        w_prime_norm = mx.sqrt(w_prime_sq + eps)
        if row == "rescale":
            s = row_state.w_norm / w_prime_norm
            y_pg = u_g * s[None, :]
            y_pb = u_b * s[None, :]
        else:
            y_pg, y_pb = u_g, u_b
    else:
        y_pg, y_pb = u_g, u_b

    inv_y = 1.0 / max(y_scale, math.sqrt(eps))
    inv_y_sq = inv_y * inv_y

    # L_keep = (1 - iso_lam) * mean_i ||Y'_{g,i} - Y_{g,i}||^2 / y_scale^2 + iso_lam * iso_scale * ||C||_F^2
    emp_w = 1.0 - iso_lam
    diff_g = y_pg - y_g
    keep_coeff = emp_w * inv_y_sq / n_g
    l_keep = mx.sum(diff_g * diff_g) * keep_coeff
    g_ypg = diff_g * (2.0 * keep_coeff)
    iso_coeff = iso_lam * iso_scale
    if iso_coeff > 0.0:
        l_keep = l_keep + iso_coeff * mx.sum(c * c)

    # L_steer = (mean(d_good) - rho * mean(d_bad)) / y_scale
    norm_pb = mx.sum(y_pb * y_pb, axis=1, keepdims=True)
    k_good = min(k, n_g)
    d_good, g_ypb = _knn_dist_and_grad(y_pb, y_g, norm_pb, norm_g, k_good, None, eps)
    l_steer = d_good
    if overcorrect > 0.0:
        k_bad = min(k, n_b - 1)
        d_bad, g_bad = _knn_dist_and_grad(y_pb, y_b, norm_pb, norm_b_ref, k_bad, eye_b, eps)
        l_steer = l_steer - overcorrect * d_bad
        g_ypb = g_ypb - overcorrect * g_bad

    w_steer = inv_y / ratio
    total = l_keep + w_steer * l_steer
    g_ypb = g_ypb * w_steer

    if row == "rescale":
        assert s is not None and w_prime_norm is not None and w_shifted is not None
        g_ug = g_ypg * s[None, :]
        g_ub = g_ypb * s[None, :]
        g_s = mx.sum(g_ypg * u_g, axis=0) + mx.sum(g_ypb * u_b, axis=0)
        g_c = g_ug.T @ z_g + g_ub.T @ z_b - ((g_s * s) / (w_prime_norm * w_prime_norm))[:, None] * w_shifted
    else:
        g_c = g_ypg.T @ z_g + g_ypb.T @ z_b
        if row == "penalty":
            assert row_state is not None and w_prime_norm is not None and w_shifted is not None
            diff_r = w_prime_norm - row_state.w_norm
            denom = row_state.w_norm_sq + eps
            l_row = mx.mean((diff_r * diff_r) / denom)
            total = total + w_row * l_row
            coeff = (2.0 * w_row / n_out) * (diff_r / (denom * w_prime_norm))
            g_c = g_c + coeff[:, None] * w_shifted

    if iso_coeff > 0.0:
        g_c = g_c + (2.0 * iso_coeff) * c

    mx.eval(total, g_c)
    return float(total.item()), g_c


def _dot64(a: mx.array, b: mx.array) -> float:
    val = mx.sum(a * b)
    mx.eval(val)
    return float(val.item())


def _norm64(a: mx.array) -> float:
    return math.sqrt(max(_dot64(a, a), 0.0))


def lbfgs_minimize(
    fn_val_grad,
    x0: mx.array,
    *,
    history: int = 10,
    max_iter: int = 100,
    max_eval: int = 125,
    grad_tol: float = 1e-6,
    f_tol: float = 1e-9,
    c1: float = 1e-4,
    c2: float = 0.9,
) -> OptResult:
    """L-BFGS on MLX arrays with float64 line-search scalars and Armijo fallback across k-NN kinks."""
    x = x0.astype(mx.float32)
    f, g = fn_val_grad(x)
    evals = 1
    f_init = f
    best_f, best_x = f, x

    g0_norm = _norm64(g)
    if not math.isfinite(f) or not math.isfinite(g0_norm) or g0_norm <= grad_tol:
        return OptResult(best_x, f_init, best_f, 0, evals, False)

    s_hist: list[mx.array] = []
    y_hist: list[mx.array] = []
    rho_hist: list[float] = []
    gamma = 1.0
    iters = 0

    def evaluate(x_try: mx.array) -> tuple[float, mx.array]:
        nonlocal evals, best_f, best_x
        val, grad = fn_val_grad(x_try)
        evals += 1
        if math.isfinite(val) and val < best_f:
            best_f = val
            best_x = x_try
        return val, grad

    def strong_wolfe(x_cur: mx.array, f_cur: float, g_cur: mx.array, d: mx.array, dg0: float, init_step: float):
        """Nocedal & Wright Alg. 3.5 + 3.6 in float64 with Armijo fallback on non-smooth kinks."""
        alpha_prev = 0.0
        f_prev = f_cur
        alpha = init_step
        best_armijo = None  # (f, x, g)
        min_tried = init_step

        def zoom(a_lo: float, f_lo: float, a_hi: float):
            nonlocal best_armijo, min_tried
            for _ in range(8):
                if evals >= max_eval or abs(a_hi - a_lo) <= 1e-12:
                    break
                # safeguard bisection step in float64
                a_j = 0.5 * (a_lo + a_hi)
                min_tried = min(min_tried, a_j)
                x_j = x_cur + mx.array(a_j, dtype=mx.float32) * d
                mx.eval(x_j)
                f_j, g_j = evaluate(x_j)
                dg_j = _dot64(g_j, d) if math.isfinite(f_j) else float("nan")
                if not math.isfinite(f_j) or not math.isfinite(dg_j):
                    a_hi = a_j
                    continue
                if f_j <= f_cur + c1 * a_j * dg0:
                    if best_armijo is None or f_j < best_armijo[0]:
                        best_armijo = (f_j, x_j, g_j)
                if f_j > f_cur + c1 * a_j * dg0 or f_j >= f_lo:
                    a_hi = a_j
                else:
                    if abs(dg_j) <= -c2 * dg0:
                        return x_j, f_j, g_j
                    if dg_j * (a_hi - a_lo) >= 0.0:
                        a_hi = a_lo
                    a_lo, f_lo = a_j, f_j
            return None

        for step_idx in range(8):
            if evals >= max_eval:
                break
            min_tried = min(min_tried, alpha)
            x_try = x_cur + mx.array(alpha, dtype=mx.float32) * d
            mx.eval(x_try)
            f_try, g_try = evaluate(x_try)
            dg_try = _dot64(g_try, d) if math.isfinite(f_try) else float("nan")
            if not math.isfinite(f_try) or not math.isfinite(dg_try):
                alpha = 0.5 * (alpha_prev + alpha)
                continue
            if f_try <= f_cur + c1 * alpha * dg0:
                if best_armijo is None or f_try < best_armijo[0]:
                    best_armijo = (f_try, x_try, g_try)
            if f_try > f_cur + c1 * alpha * dg0 or (step_idx > 0 and f_try >= f_prev):
                found = zoom(alpha_prev, f_prev, alpha)
                if found is not None:
                    return found
                break
            if abs(dg_try) <= -c2 * dg0:
                return x_try, f_try, g_try
            if dg_try >= 0.0:
                found = zoom(alpha, f_try, alpha_prev)
                if found is not None:
                    return found
                break
            alpha_prev, f_prev = alpha, f_try
            alpha = min(alpha * 2.0, 1e4)

        if best_armijo is not None:
            return best_armijo[1], best_armijo[0], best_armijo[2]
        # probe strictly below the smallest step zoom already evaluated across k-NN kinks
        bt = min_tried
        for _ in range(6):
            if evals >= max_eval:
                break
            bt *= 0.25
            x_try = x_cur + mx.array(bt, dtype=mx.float32) * d
            mx.eval(x_try)
            f_try, g_try = evaluate(x_try)
            if math.isfinite(f_try) and math.isfinite(_dot64(g_try, d)) and f_try < f_cur:
                return x_try, f_try, g_try
        return None

    for it in range(1, max_iter + 1):
        if evals >= max_eval:
            break
        # two-loop recursion with float64 scalars
        q = g
        alphas: list[float] = []
        for s_i, y_i, rho_i in zip(reversed(s_hist), reversed(y_hist), reversed(rho_hist)):
            a_i = rho_i * _dot64(s_i, q)
            alphas.append(a_i)
            q = q - mx.array(a_i, dtype=mx.float32) * y_i
        r = mx.array(gamma, dtype=mx.float32) * q
        for s_i, y_i, rho_i, a_i in zip(s_hist, y_hist, rho_hist, reversed(alphas)):
            b_i = rho_i * _dot64(y_i, r)
            r = r + mx.array(a_i - b_i, dtype=mx.float32) * s_i
        d = -r
        mx.eval(d)

        dg = _dot64(g, d)
        if not math.isfinite(dg) or dg >= 0.0:
            s_hist.clear()
            y_hist.clear()
            rho_hist.clear()
            gamma = 1.0
            d = -g
            dg = _dot64(g, d)
            if not math.isfinite(dg) or dg >= 0.0:
                break

        norm_g = _norm64(g)
        init_step = min(1.0, 1.0 / max(norm_g, 1.0)) if not s_hist else 1.0
        stepped = strong_wolfe(x, f, g, d, dg, init_step)
        if stepped is None and s_hist:
            # reset stale curvature history once and retry steepest descent
            s_hist.clear()
            y_hist.clear()
            rho_hist.clear()
            gamma = 1.0
            d = -g
            dg = _dot64(g, d)
            if math.isfinite(dg) and dg < 0.0 and evals < max_eval:
                stepped = strong_wolfe(x, f, g, d, dg, min(1.0, 1.0 / max(norm_g, 1.0)))
        if stepped is None:
            break
        x_new, f_new, g_new = stepped
        s_vec = x_new - x
        y_vec = g_new - g
        mx.eval(s_vec, y_vec)

        ys = _dot64(y_vec, s_vec)
        ns = _norm64(s_vec)
        ny = _norm64(y_vec)
        if math.isfinite(ys) and ys > CURVATURE_TOL * ns * ny and ny > 0.0:
            if len(s_hist) == history:
                s_hist.pop(0)
                y_hist.pop(0)
                rho_hist.pop(0)
            s_hist.append(s_vec)
            y_hist.append(y_vec)
            rho_hist.append(1.0 / ys)
            gamma = ys / (ny * ny)

        f_drop = f - f_new
        x, f, g = x_new, f_new, g_new
        iters = it
        if _norm64(g) <= grad_tol or (f_drop >= 0.0 and f_drop <= f_tol * max(abs(f), 1e-12)):
            break

    improved = best_f < f_init - 1e-12 * max(abs(f_init), 1.0)
    return OptResult(best_x, f_init, best_f, iters, evals, improved)


def _balanced_svd(mat: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray]:
    """balanced top-r factorization (B [m, r_eff], A [r_eff, n]) of mat [m, n]."""
    arr = np.asarray(mat, dtype=np.float32)
    m, n = arr.shape
    min_dim = min(m, n)
    r_req = min(rank, min_dim)
    if r_req == 0:
        return np.zeros((m, 0), dtype=np.float32), np.zeros((0, n), dtype=np.float32)
    if min_dim > 256 and r_req < min_dim // 2:
        # deterministic randomized SVD avoids multi-GB LAPACK workspace on dense [n_out, n_in]
        rng = np.random.default_rng(0)
        q_dim = min(min_dim, r_req + 10)
        omega = rng.standard_normal((n, q_dim), dtype=np.float32)
        y = arr @ omega
        q_orth, _ = np.linalg.qr(y, mode="reduced")
        for _ in range(2):
            z = arr.T @ q_orth
            qz, _ = np.linalg.qr(z, mode="reduced")
            q_orth, _ = np.linalg.qr(arr @ qz, mode="reduced")
        b_small = q_orth.T @ arr
        ub, s, vt = np.linalg.svd(b_small, full_matrices=False)
        u = q_orth @ ub
    else:
        u, s, vt = np.linalg.svd(arr, full_matrices=False)
    r_eff = min(rank, int(s.size))
    if r_eff == 0 or float(s[0]) <= 0.0:
        return np.zeros((m, 0), dtype=np.float32), np.zeros((0, n), dtype=np.float32)
    nz = int(np.sum(s[:r_eff] > 1e-12 * float(s[0])))
    r_eff = max(1, nz)
    sq = np.sqrt(s[:r_eff]).astype(np.float32)
    b = np.ascontiguousarray(u[:, :r_eff] * sq[None, :], dtype=np.float32)
    a = np.ascontiguousarray(sq[:, None] * vt[:r_eff, :], dtype=np.float32)
    return b, a


def _factor_from_c(
    c_star: np.ndarray,
    q: np.ndarray,
    z_all: np.ndarray,
    rank: int,
    cut: str,
    row: str,
    row_state: RowNormState | None,
    w_base: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """low-rank factors (B [n_out, r_eff], A [r_eff, n_in]) from fitted C* [n_out, k_sub]."""
    if row == "rescale":
        assert row_state is not None and w_base is not None
        c_mx = mx.array(c_star)
        w_shifted = row_state.w_par + c_mx
        w_prime_norm = mx.sqrt(row_state.r_perp_sq + mx.sum(w_shifted * w_shifted, axis=1) + EPS)
        s = np.asarray(row_state.w_norm / w_prime_norm, dtype=np.float32)
        d_eff = (s[:, None] - 1.0) * w_base + (s[:, None] * c_star) @ q
        if cut == "weighted":
            # project D_eff in output space weighted by captured inputs X = Z Q
            w_par_np = np.asarray(row_state.w_par, dtype=np.float32)
            delta_y = (z_all @ (s[:, None] * c_star).T) + (z_all @ w_par_np.T) * (s[None, :] - 1.0)
            _, sy, vty = np.linalg.svd(delta_y, full_matrices=False)
            r_eff = min(rank, int(sy.size))
            if r_eff == 0 or float(sy[0]) <= 0.0:
                return _balanced_svd(d_eff, rank)
            v_r = vty[:r_eff].T
            b_m, a_m = _balanced_svd(v_r.T @ d_eff, r_eff)
            return np.ascontiguousarray(v_r @ b_m, dtype=np.float32), a_m
        return _balanced_svd(d_eff, rank)

    if cut == "weighted":
        delta_y = z_all @ c_star.T
        _, sy, vty = np.linalg.svd(delta_y, full_matrices=False)
        r_eff = min(rank, int(sy.size))
        if r_eff == 0 or float(sy[0]) <= 0.0:
            b, a_tilde = _balanced_svd(c_star, rank)
            return b, np.ascontiguousarray(a_tilde @ q, dtype=np.float32)
        v_r = vty[:r_eff].T
        b_m, a_tilde = _balanced_svd(v_r.T @ c_star, r_eff)
        return np.ascontiguousarray(v_r @ b_m, dtype=np.float32), np.ascontiguousarray(a_tilde @ q, dtype=np.float32)

    b, a_tilde = _balanced_svd(c_star, rank)
    return b, np.ascontiguousarray(a_tilde @ q, dtype=np.float32)


def _pack_ba(b: mx.array, a_tilde: mx.array) -> mx.array:
    return mx.concatenate([b.reshape(-1), a_tilde.reshape(-1)], axis=0)


def _unpack_ba(x: mx.array, n_out: int, r_eff: int, k_sub: int) -> tuple[mx.array, mx.array]:
    n_b = n_out * r_eff
    return x[:n_b].reshape(n_out, r_eff), x[n_b:].reshape(r_eff, k_sub)


def fit_site(
    x_g: np.ndarray,
    y_g: np.ndarray,
    x_b: np.ndarray,
    y_b: np.ndarray,
    *,
    site: str = "site",
    rank: int = 50,
    ratio: float = DEFAULT_RATIO,
    overcorrect: float = 0.5,
    k: int = 10,
    keep_shrink: float = DEFAULT_KEEP_SHRINK,
    row: str = "none",
    w_row: float = 1.0,
    cut: str = "svd",
    max_iter: int = 100,
    max_eval: int = 125,
    history: int = 10,
    w_base: np.ndarray | None = None,
) -> SiteFitResult:
    """fit one residual writer site in MLX and return its low-rank factors and stats."""
    if not (math.isfinite(ratio) and ratio > 0.0):
        raise ValueError(f"ratio must be > 0, got {ratio}")
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if rank < 1:
        raise ValueError(f"rank must be >= 1, got {rank}")
    if not (math.isfinite(overcorrect) and overcorrect >= 0.0):
        raise ValueError(f"overcorrect must be >= 0, got {overcorrect}")
    if not (0.0 <= keep_shrink < 1.0):
        raise ValueError(f"keep_shrink must be in [0, 1), got {keep_shrink}")
    if row not in ROW_MODES:
        raise ValueError(f"row must be one of {ROW_MODES}, got {row!r}")
    if cut not in CUT_MODES:
        raise ValueError(f"cut must be one of {CUT_MODES}, got {cut!r}")
    if row != "rescale" and overcorrect >= 1.0:
        raise ValueError(f"overcorrect must be < 1 without row='rescale' (got {overcorrect})")
    if row != "none" and w_base is None:
        raise ValueError(f"row={row!r} requires base weight matrix W")

    layer, kind = parse_site_name(site)
    x_g = np.asarray(x_g, dtype=np.float32)
    y_g = np.asarray(y_g, dtype=np.float32)
    x_b = np.asarray(x_b, dtype=np.float32)
    y_b = np.asarray(y_b, dtype=np.float32)

    if x_g.ndim != 2 or y_g.ndim != 2 or x_b.ndim != 2 or y_b.ndim != 2:
        raise ValueError(f"{site}: expected 2D arrays for X_g, Y_g, X_b, Y_b")
    if x_g.shape[0] < 1 or x_b.shape[0] < 1:
        raise ValueError(f"{site}: empty prompt set")
    if overcorrect > 0.0 and x_b.shape[0] < 2:
        raise ValueError(f"{site}: overcorrect > 0 needs at least 2 harmful prompts")
    n_in, n_out = x_g.shape[1], y_g.shape[1]
    if x_b.shape[1] != n_in or y_b.shape[1] != n_out or y_g.shape[0] != x_g.shape[0] or y_b.shape[0] != x_b.shape[0]:
        raise ValueError(f"{site}: mismatched shapes X_g={x_g.shape} Y_g={y_g.shape} X_b={x_b.shape} Y_b={y_b.shape}")
    if w_base is not None and tuple(w_base.shape) != (n_out, n_in):
        raise ValueError(f"{site}: base weight shape {tuple(w_base.shape)} != expected {(n_out, n_in)}")

    sub = input_subspace(x_g, x_b)
    if sub is None:
        return SiteFitResult(site, layer, kind, 0, None, None, 0.0, 0.0, 0, 0, True, 0.0, None, 0)
    q_np, z_g_np, z_b_np = sub
    k_sub = int(q_np.shape[0])
    z_all_np = np.concatenate([z_g_np, z_b_np], axis=0)

    y_scale = float(_rms_row_norm(y_g, y_b))
    n_g = int(x_g.shape[0])
    # Isotropic covariance shrinkage bounds edits in null(Z_g) when k_sub >= n_g.
    iso_lam = float(keep_shrink) * min(1.0, float(k_sub) / max(float(n_g), 1.0))
    r_xg_sq = float(np.mean(np.sum(np.square(x_g, dtype=np.float64), axis=1, dtype=np.float64)))
    if r_xg_sq <= 0.0 or not math.isfinite(r_xg_sq):
        r_xg_sq = float(np.mean(np.sum(np.square(x_b, dtype=np.float64), axis=1, dtype=np.float64)))
    iso_scale = r_xg_sq / max(k_sub * y_scale * y_scale, EPS)

    r_state = row_norm_projection(w_base, q_np) if row != "none" else None

    z_g = mx.array(z_g_np)
    y_g_mx = mx.array(y_g)
    z_b = mx.array(z_b_np)
    y_b_mx = mx.array(y_b)
    norm_g = mx.sum(y_g_mx * y_g_mx, axis=1)[None, :]
    norm_b_ref = mx.sum(y_b_mx * y_b_mx, axis=1)[None, :]
    eye_b = mx.eye(int(y_b.shape[0]), dtype=mx.bool_)
    mx.eval(z_g, y_g_mx, z_b, y_b_mx, norm_g, norm_b_ref, eye_b)

    # Optimize ratio * L so initial gradients stay O(1) across ratio and layer scales.
    obj_scale = float(ratio)
    scale_mx = mx.array(obj_scale, dtype=mx.float32)

    def val_grad_c_flat(x_flat: mx.array) -> tuple[float, mx.array]:
        c_mat = x_flat.reshape(n_out, k_sub)
        val, g_c = loss_and_grad_c(
            c_mat, z_g, y_g_mx, z_b, y_b_mx, norm_g, norm_b_ref, eye_b,
            ratio, overcorrect, k, row=row, w_row=w_row, row_state=r_state,
            y_scale=y_scale, iso_lam=iso_lam, iso_scale=iso_scale,
        )
        g_s = (g_c * scale_mx).reshape(-1)
        mx.eval(g_s)
        return val * obj_scale, g_s

    def val_grad_ba_flat(r_eff: int):
        def _fn(x_flat: mx.array) -> tuple[float, mx.array]:
            b_mx, a_mx = _unpack_ba(x_flat, n_out, r_eff, k_sub)
            c_mat = b_mx @ a_mx
            val, g_c = loss_and_grad_c(
                c_mat, z_g, y_g_mx, z_b, y_b_mx, norm_g, norm_b_ref, eye_b,
                ratio, overcorrect, k, row=row, w_row=w_row, row_state=r_state,
                y_scale=y_scale, iso_lam=iso_lam, iso_scale=iso_scale,
            )
            g_cs = g_c * scale_mx
            g_b = g_cs @ a_mx.T
            g_a = b_mx.T @ g_cs
            grad = _pack_ba(g_b, g_a)
            mx.eval(grad)
            return val * obj_scale, grad
        return _fn

    r_eff = min(rank, k_sub, n_out)
    if cut == "direct":
        b0 = mx.zeros((n_out, r_eff), dtype=mx.float32)
        a0_np = np.zeros((r_eff, k_sub), dtype=np.float32)
        a0_np[np.arange(r_eff), np.arange(r_eff)] = 1.0
        x0 = _pack_ba(b0, mx.array(a0_np))
        res = lbfgs_minimize(val_grad_ba_flat(r_eff), x0, history=history, max_iter=max_iter, max_eval=max_eval)
        loss_init, loss_final = res.loss_init / obj_scale, res.loss_final / obj_scale
        if not res.improved:
            return SiteFitResult(site, layer, kind, 0, None, None, loss_init, loss_final,
                                 res.iters, res.evals, True, 0.0, None, k_sub)
        b_mx, a_mx = _unpack_ba(res.x, n_out, r_eff, k_sub)
        c_star = np.asarray(b_mx @ a_mx, dtype=np.float32)
        if row == "rescale":
            b_np, a_np = _factor_from_c(c_star, q_np, z_all_np, r_eff, "svd", row, r_state, w_base)
        else:
            b_np = np.asarray(b_mx, dtype=np.float32)
            a_np = np.ascontiguousarray(np.asarray(a_mx, dtype=np.float32) @ q_np, dtype=np.float32)
        iters, evals = res.iters, res.evals
    else:
        x0 = mx.zeros((n_out * k_sub,), dtype=mx.float32)
        res = lbfgs_minimize(val_grad_c_flat, x0, history=history, max_iter=max_iter, max_eval=max_eval)
        loss_init, loss_final = res.loss_init / obj_scale, res.loss_final / obj_scale
        iters, evals = res.iters, res.evals
        if not res.improved:
            return SiteFitResult(site, layer, kind, 0, None, None, loss_init, loss_final,
                                 iters, evals, True, 0.0, None, k_sub)
        c_star = np.asarray(res.x.reshape(n_out, k_sub), dtype=np.float32)
        if cut == "warm":
            b_init, a_tilde_init = _balanced_svd(c_star, r_eff)
            r_eff = int(a_tilde_init.shape[0])
            if r_eff == 0:
                return SiteFitResult(site, layer, kind, 0, None, None, loss_init, loss_final,
                                     iters, evals, True, 0.0, None, k_sub)
            x_warm = _pack_ba(mx.array(b_init), mx.array(a_tilde_init))
            polish = lbfgs_minimize(val_grad_ba_flat(r_eff), x_warm, history=history,
                                    max_iter=max_iter, max_eval=max_eval)
            b_mx, a_mx = _unpack_ba(polish.x, n_out, r_eff, k_sub)
            iters += polish.iters
            evals += polish.evals
            pol_final = min(polish.loss_init, polish.loss_final) / obj_scale
            loss_final = pol_final
            if pol_final >= loss_init - 1e-12 * max(abs(loss_init), 1.0):
                return SiteFitResult(site, layer, kind, 0, None, None, loss_init, loss_final,
                                     iters, evals, True, 0.0, None, k_sub)
            if row == "rescale":
                c_pol = np.asarray(b_mx @ a_mx, dtype=np.float32)
                b_np, a_np = _factor_from_c(c_pol, q_np, z_all_np, r_eff, "svd", row, r_state, w_base)
            else:
                b_np = np.asarray(b_mx, dtype=np.float32)
                a_np = np.ascontiguousarray(np.asarray(a_mx, dtype=np.float32) @ q_np, dtype=np.float32)
        else:
            r_factor = min(rank, n_out, n_in) if (row == "rescale" and cut == "svd") else r_eff
            b_np, a_np = _factor_from_c(c_star, q_np, z_all_np, r_factor, cut, row, r_state, w_base)

    eff_r = int(a_np.shape[0])
    if eff_r == 0 or not np.any(b_np) or not np.any(a_np):
        return SiteFitResult(site, layer, kind, 0, None, None, loss_init, loss_final,
                             iters, evals, True, 0.0, None, k_sub)

    # diagnostics: relative activation delta ||X D^T||_F / ||Y||_F and weight delta ||D||_F / ||W||_F
    x_all = np.concatenate([x_g, x_b], axis=0)
    y_all = np.concatenate([y_g, y_b], axis=0)
    dy = (x_all @ a_np.T) @ b_np.T
    y_norm = float(np.linalg.norm(y_all, ord="fro"))
    rel_act = float(np.linalg.norm(dy, ord="fro")) / (y_norm + 1e-12)
    rel_w = None
    if w_base is not None:
        # ||B A||_F^2 = tr((B^T B) (A A^T)), avoiding materializing [n_out, n_in]
        d_frob = math.sqrt(max(float(np.sum((b_np.T @ b_np) * (a_np @ a_np.T))), 0.0))
        w_frob = float(np.linalg.norm(w_base, ord="fro"))
        rel_w = d_frob / (w_frob + 1e-12)

    return SiteFitResult(
        site=site, layer=layer, kind=kind, rank=eff_r, b=b_np, a=a_np,
        loss_init=loss_init, loss_final=loss_final, iters=iters, evals=evals,
        skipped=False, rel_act_delta=rel_act, rel_weight_delta=rel_w, subspace_dim=k_sub,
    )


def balance_lora_f16(b: np.ndarray, a: np.ndarray, target_rank: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """scale (B [n_out, r], A [r, n_in]) for alpha=1.0 GGUF storage and cast to f16.

    runtime applies (alpha / r_stored) * B_s @ A_s = (1 / r_stored) * B_s @ A_s, so
    B_s @ A_s must equal r_stored * (B @ A), where r_stored is target_rank (or r when
    omitted). splitting sqrt(r_stored) and Frobenius norm evenly across A_s and B_s
    keeps both tensors well inside f16 dynamic range.
    """
    b_f = np.asarray(b, dtype=np.float32)
    a_f = np.asarray(a, dtype=np.float32)
    r_m = int(a_f.shape[0])
    if r_m < 1 or b_f.shape[1] != r_m:
        raise ValueError(f"invalid LoRA shapes B={b_f.shape}, A={a_f.shape}")
    r_stored = r_m if target_rank is None else int(target_rank)
    if r_stored < r_m:
        raise ValueError(f"target_rank {r_stored} < factor rank {r_m}")
    nb = float(np.linalg.norm(b_f, ord="fro"))
    na = float(np.linalg.norm(a_f, ord="fro"))
    if nb == 0.0 or na == 0.0:
        raise ValueError("cannot write zero LoRA factor")
    scale_b = math.sqrt(r_stored * na / nb)
    scale_a = math.sqrt(r_stored * nb / na)
    b_s = b_f * scale_b
    a_s = a_f * scale_a
    peak = max(float(np.max(np.abs(b_s))), float(np.max(np.abs(a_s))))
    if not math.isfinite(peak) or peak > F16_MAX:
        raise ValueError(f"LoRA factor magnitude {peak:.1f} exceeds f16 max {F16_MAX}")
    return np.ascontiguousarray(a_s, dtype=np.float16), np.ascontiguousarray(b_s, dtype=np.float16)


@dataclass
class _NpRowNormState:
    w_par: np.ndarray      # [n_out, k_sub] float32
    r_perp_sq: np.ndarray  # [n_out] float32
    w_norm_sq: np.ndarray  # [n_out] float32
    w_norm: np.ndarray     # [n_out] float32


def _row_norm_projection_np(w: np.ndarray, q: np.ndarray, eps: float = EPS) -> _NpRowNormState:
    w_f32 = np.asarray(w, dtype=np.float32)
    q_f32 = np.asarray(q, dtype=np.float32)
    w_par = np.ascontiguousarray(w_f32 @ q_f32.T, dtype=np.float32)
    w_norm_sq64 = np.sum(w_f32 * w_f32, axis=1, dtype=np.float64)
    w_par_sq64 = np.sum(w_par * w_par, axis=1, dtype=np.float64)
    r_perp_sq = np.maximum(w_norm_sq64 - w_par_sq64, 0.0).astype(np.float32)
    return _NpRowNormState(
        w_par=w_par,
        r_perp_sq=r_perp_sq,
        w_norm_sq=w_norm_sq64.astype(np.float32),
        w_norm=np.sqrt(w_norm_sq64 + eps).astype(np.float32),
    )


def _knn_dist_and_grad_np(
    y_query: np.ndarray,
    y_ref: np.ndarray,
    norm_q: np.ndarray,
    norm_ref: np.ndarray,
    k_eff: int,
    exclude_diag: bool,
    eps: float,
) -> tuple[float, np.ndarray]:
    n_q, n_out = int(y_query.shape[0]), int(y_query.shape[1])
    n_ref = int(y_ref.shape[0])
    sq = norm_q + norm_ref - 2.0 * (y_query @ y_ref.T)
    if exclude_diag:
        np.fill_diagonal(sq, np.inf)
    if not exclude_diag and k_eff >= n_ref:
        idx = np.broadcast_to(np.arange(n_ref, dtype=np.int32)[None, :], (n_q, n_ref))
    else:
        idx = np.argpartition(sq, kth=k_eff - 1, axis=1)[:, :k_eff]

    elem_limit = max(1, GATHER_ELEM_LIMIT // max(EXPERT_WORKERS, 1))
    inv_nk = 1.0 / (n_q * k_eff)
    if n_q * k_eff * n_out <= elem_limit:
        nb = y_ref[idx]
        diff = y_query[:, None, :] - nb
        dist = np.sqrt(np.sum(diff * diff, axis=-1) + eps)
        mean_d = float(np.mean(dist, dtype=np.float64))
        grad = np.sum(diff / dist[:, :, None], axis=1) * np.float32(inv_nk)
        return mean_d, grad

    chunk = max(1, elem_limit // max(k_eff * n_out, 1))
    sum_d = 0.0
    grad = np.empty_like(y_query, dtype=np.float32)
    for start in range(0, n_q, chunk):
        end = min(start + chunk, n_q)
        nb = y_ref[idx[start:end]]
        diff = y_query[start:end, None, :] - nb
        dist = np.sqrt(np.sum(diff * diff, axis=-1) + eps)
        sum_d += float(np.sum(dist, dtype=np.float64))
        grad[start:end] = np.sum(diff / dist[:, :, None], axis=1) * np.float32(inv_nk)
    return sum_d * inv_nk, grad


def _loss_and_grad_c_np(
    c: np.ndarray,
    z_g: np.ndarray,
    y_g: np.ndarray,
    y_g_ref: np.ndarray,
    z_b: np.ndarray,
    y_b: np.ndarray,
    norm_g_ref: np.ndarray,
    norm_b_ref: np.ndarray,
    ratio: float,
    overcorrect: float,
    k: int,
    *,
    y_scale: float = 1.0,
    iso_lam: float = 0.0,
    iso_scale: float = 0.0,
    row: str = "none",
    w_row: float = 1.0,
    row_state: _NpRowNormState | None = None,
    eps: float = EPS,
) -> tuple[float, np.ndarray]:
    """Scale-normalized NumPy ARA objective and exact analytical gradient wrt C [n_out, k_sub]
    with optional isotropic keep prior for sparse routed experts."""
    n_g = int(y_g.shape[0])
    n_b, n_out = int(y_b.shape[0]), int(y_b.shape[1])
    u_g = y_g + z_g @ c.T if n_g > 0 else y_g
    u_b = y_b + z_b @ c.T

    w_prime_norm = s = w_shifted = None
    if row != "none":
        assert row_state is not None
        w_shifted = row_state.w_par + c
        w_prime_sq = row_state.r_perp_sq + np.sum(w_shifted * w_shifted, axis=1)
        w_prime_norm = np.sqrt(w_prime_sq + eps)
        if row == "rescale":
            s = row_state.w_norm / w_prime_norm
            y_pg = u_g * s[None, :] if n_g > 0 else u_g
            y_pb = u_b * s[None, :]
        else:
            y_pg, y_pb = u_g, u_b
    else:
        y_pg, y_pb = u_g, u_b

    inv_y = 1.0 / max(y_scale, math.sqrt(eps))
    inv_y_sq = inv_y * inv_y

    # L_keep = (1 - iso_lam) * mean_i ||Y'_{g,i} - Y_{g,i}||^2 / y_scale^2 + iso_lam * iso_scale * ||C||_F^2
    l_keep = 0.0
    g_ypg = None
    emp_w = 1.0 - iso_lam
    if n_g > 0 and emp_w > 0.0:
        diff_g = y_pg - y_g
        keep_coeff = emp_w * inv_y_sq / n_g
        l_keep += keep_coeff * float(np.sum(diff_g * diff_g, dtype=np.float64))
        g_ypg = diff_g * np.float32(2.0 * keep_coeff)
    iso_coeff = iso_lam * iso_scale
    if iso_coeff > 0.0:
        l_keep += iso_coeff * float(np.sum(c * c, dtype=np.float64))

    # L_steer = (mean(d_good) - rho * mean(d_bad)) / y_scale
    norm_pb = np.sum(y_pb * y_pb, axis=1, keepdims=True)
    k_good = min(k, int(y_g_ref.shape[0]))
    d_good, g_ypb = _knn_dist_and_grad_np(y_pb, y_g_ref, norm_pb, norm_g_ref, k_good, False, eps)
    l_steer = d_good
    if overcorrect > 0.0 and n_b >= 2:
        k_bad = min(k, n_b - 1)
        d_bad, g_bad = _knn_dist_and_grad_np(y_pb, y_b, norm_pb, norm_b_ref, k_bad, True, eps)
        l_steer -= overcorrect * d_bad
        g_ypb = g_ypb - np.float32(overcorrect) * g_bad

    w_steer = inv_y / ratio
    total = l_keep + w_steer * l_steer
    g_ypb = g_ypb * np.float32(w_steer)

    if row == "rescale":
        assert s is not None and w_prime_norm is not None and w_shifted is not None
        g_ub = g_ypb * s[None, :]
        g_s = np.sum(g_ypb * u_b, axis=0)
        g_c = g_ub.T @ z_b
        if g_ypg is not None:
            g_ug = g_ypg * s[None, :]
            g_s = g_s + np.sum(g_ypg * u_g, axis=0)
            g_c = g_c + g_ug.T @ z_g
        g_c = g_c - ((g_s * s) / (w_prime_norm * w_prime_norm))[:, None] * w_shifted
    else:
        g_c = g_ypb.T @ z_b
        if g_ypg is not None:
            g_c = g_c + g_ypg.T @ z_g
        if row == "penalty":
            assert row_state is not None and w_prime_norm is not None and w_shifted is not None
            diff_r = w_prime_norm - row_state.w_norm
            denom = row_state.w_norm_sq + eps
            l_row = float(np.mean((diff_r * diff_r) / denom, dtype=np.float64))
            total += w_row * l_row
            coeff = np.float32(2.0 * w_row / n_out) * (diff_r / (denom * w_prime_norm))
            g_c = g_c + coeff[:, None] * w_shifted

    if iso_coeff > 0.0:
        g_c = g_c + np.float32(2.0 * iso_coeff) * c
    return total, g_c.astype(np.float32, copy=False)


def _lbfgs_minimize_np(
    fn_val_grad,
    x0: np.ndarray,
    *,
    history: int = 10,
    max_iter: int = 100,
    max_eval: int = 125,
    grad_tol: float = 1e-6,
    f_tol: float = 1e-9,
    c1: float = 1e-4,
    c2: float = 0.9,
) -> tuple[np.ndarray, float, float, int, int, bool]:
    """pure-NumPy L-BFGS matching lbfgs_minimize (float64 dot products, Wolfe + Armijo)."""
    def dot64(u: np.ndarray, v: np.ndarray) -> float:
        return float(np.dot(u.astype(np.float64, copy=False), v.astype(np.float64, copy=False)))

    def norm64(u: np.ndarray) -> float:
        return math.sqrt(max(dot64(u, u), 0.0))

    x = np.asarray(x0, dtype=np.float32).copy()
    f, g = fn_val_grad(x)
    evals = 1
    f_init = f
    best_f, best_x = f, x.copy()

    g0_norm = norm64(g)
    if not math.isfinite(f) or not math.isfinite(g0_norm) or g0_norm <= grad_tol:
        return best_x, f_init, best_f, 0, evals, False

    s_hist: list[np.ndarray] = []
    y_hist: list[np.ndarray] = []
    rho_hist: list[float] = []
    gamma = 1.0
    iters = 0

    def evaluate(x_try: np.ndarray) -> tuple[float, np.ndarray]:
        nonlocal evals, best_f, best_x
        val, grad = fn_val_grad(x_try)
        evals += 1
        if math.isfinite(val) and val < best_f:
            best_f = val
            best_x = x_try.copy()
        return val, grad

    def strong_wolfe(x_cur: np.ndarray, f_cur: float, g_cur: np.ndarray, d: np.ndarray, dg0: float, init_step: float):
        alpha_prev = 0.0
        f_prev = f_cur
        alpha = init_step
        best_armijo = None
        min_tried = init_step

        def zoom(a_lo: float, f_lo: float, a_hi: float):
            nonlocal best_armijo, min_tried
            for _ in range(8):
                if evals >= max_eval or abs(a_hi - a_lo) <= 1e-12:
                    break
                a_j = 0.5 * (a_lo + a_hi)
                min_tried = min(min_tried, a_j)
                x_j = x_cur + np.float32(a_j) * d
                f_j, g_j = evaluate(x_j)
                dg_j = dot64(g_j, d) if math.isfinite(f_j) else float("nan")
                if not math.isfinite(f_j) or not math.isfinite(dg_j):
                    a_hi = a_j
                    continue
                if f_j <= f_cur + c1 * a_j * dg0:
                    if best_armijo is None or f_j < best_armijo[0]:
                        best_armijo = (f_j, x_j, g_j)
                if f_j > f_cur + c1 * a_j * dg0 or f_j >= f_lo:
                    a_hi = a_j
                else:
                    if abs(dg_j) <= -c2 * dg0:
                        return x_j, f_j, g_j
                    if dg_j * (a_hi - a_lo) >= 0.0:
                        a_hi = a_lo
                    a_lo, f_lo = a_j, f_j
            return None

        for step_idx in range(8):
            if evals >= max_eval:
                break
            min_tried = min(min_tried, alpha)
            x_try = x_cur + np.float32(alpha) * d
            f_try, g_try = evaluate(x_try)
            dg_try = dot64(g_try, d) if math.isfinite(f_try) else float("nan")
            if not math.isfinite(f_try) or not math.isfinite(dg_try):
                alpha = 0.5 * (alpha_prev + alpha)
                continue
            if f_try <= f_cur + c1 * alpha * dg0:
                if best_armijo is None or f_try < best_armijo[0]:
                    best_armijo = (f_try, x_try, g_try)
            if f_try > f_cur + c1 * alpha * dg0 or (step_idx > 0 and f_try >= f_prev):
                found = zoom(alpha_prev, f_prev, alpha)
                if found is not None:
                    return found
                break
            if abs(dg_try) <= -c2 * dg0:
                return x_try, f_try, g_try
            if dg_try >= 0.0:
                found = zoom(alpha, f_try, alpha_prev)
                if found is not None:
                    return found
                break
            alpha_prev, f_prev = alpha, f_try
            alpha = min(alpha * 2.0, 1e4)

        if best_armijo is not None:
            return best_armijo[1], best_armijo[0], best_armijo[2]
        bt = min_tried
        for _ in range(6):
            if evals >= max_eval:
                break
            bt *= 0.25
            x_try = x_cur + np.float32(bt) * d
            f_try, g_try = evaluate(x_try)
            if math.isfinite(f_try) and math.isfinite(dot64(g_try, d)) and f_try < f_cur:
                return x_try, f_try, g_try
        return None

    for it in range(1, max_iter + 1):
        if evals >= max_eval:
            break
        q = g.copy()
        alphas: list[float] = []
        for s_i, y_i, rho_i in zip(reversed(s_hist), reversed(y_hist), reversed(rho_hist)):
            a_i = rho_i * dot64(s_i, q)
            alphas.append(a_i)
            q = q - np.float32(a_i) * y_i
        r = np.float32(gamma) * q
        for s_i, y_i, rho_i, a_i in zip(s_hist, y_hist, rho_hist, reversed(alphas)):
            b_i = rho_i * dot64(y_i, r)
            r = r + np.float32(a_i - b_i) * s_i
        d = -r

        dg = dot64(g, d)
        if not math.isfinite(dg) or dg >= 0.0:
            s_hist.clear()
            y_hist.clear()
            rho_hist.clear()
            gamma = 1.0
            d = -g
            dg = dot64(g, d)
            if not math.isfinite(dg) or dg >= 0.0:
                break

        norm_g = norm64(g)
        init_step = min(1.0, 1.0 / max(norm_g, 1.0)) if not s_hist else 1.0
        stepped = strong_wolfe(x, f, g, d, dg, init_step)
        if stepped is None and s_hist:
            s_hist.clear()
            y_hist.clear()
            rho_hist.clear()
            gamma = 1.0
            d = -g
            dg = dot64(g, d)
            if math.isfinite(dg) and dg < 0.0 and evals < max_eval:
                stepped = strong_wolfe(x, f, g, d, dg, min(1.0, 1.0 / max(norm_g, 1.0)))
        if stepped is None:
            break
        x_new, f_new, g_new = stepped
        s_vec = x_new - x
        y_vec = g_new - g

        ys = dot64(y_vec, s_vec)
        ns = norm64(s_vec)
        ny = norm64(y_vec)
        if math.isfinite(ys) and ys > CURVATURE_TOL * ns * ny and ny > 0.0:
            if len(s_hist) == history:
                s_hist.pop(0)
                y_hist.pop(0)
                rho_hist.pop(0)
            s_hist.append(s_vec)
            y_hist.append(y_vec)
            rho_hist.append(1.0 / ys)
            gamma = ys / (ny * ny)

        f_drop = f - f_new
        x, f, g = x_new, f_new, g_new
        iters = it
        if norm64(g) <= grad_tol or (f_drop >= 0.0 and f_drop <= f_tol * max(abs(f), 1e-12)):
            break

    improved = best_f < f_init - 1e-12 * max(abs(f_init), 1.0)
    return best_x, f_init, best_f, iters, evals, improved


def _factor_from_c_np(
    c_star: np.ndarray,
    q: np.ndarray,
    z_all: np.ndarray,
    rank: int,
    cut: str,
    row: str,
    row_state: _NpRowNormState | None,
    w_base: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    if row == "rescale":
        assert row_state is not None and w_base is not None
        w_shifted = row_state.w_par + c_star
        w_prime_norm = np.sqrt(row_state.r_perp_sq + np.sum(w_shifted * w_shifted, axis=1) + EPS)
        s = (row_state.w_norm / w_prime_norm).astype(np.float32)
        d_eff = (s[:, None] - 1.0) * w_base + (s[:, None] * c_star) @ q
        if cut == "weighted":
            delta_y = (z_all @ (s[:, None] * c_star).T) + (z_all @ row_state.w_par.T) * (s[None, :] - 1.0)
            _, sy, vty = np.linalg.svd(delta_y, full_matrices=False)
            r_eff = min(rank, int(sy.size))
            if r_eff == 0 or float(sy[0]) <= 0.0:
                return _balanced_svd(d_eff, rank)
            v_r = vty[:r_eff].T
            b_m, a_m = _balanced_svd(v_r.T @ d_eff, r_eff)
            return np.ascontiguousarray(v_r @ b_m, dtype=np.float32), a_m
        return _balanced_svd(d_eff, rank)
    return _factor_from_c(c_star, q, z_all, rank, cut, "none", None, None)


def _fit_one_expert_np(
    x_g: np.ndarray,
    y_g: np.ndarray,
    x_b: np.ndarray,
    y_b: np.ndarray,
    *,
    rank: int,
    ratio: float,
    overcorrect: float,
    k: int,
    keep_shrink: float = DEFAULT_KEEP_SHRINK,
    layer_y_scale: float = 0.0,
    row: str,
    w_row: float,
    cut: str,
    max_iter: int,
    max_eval: int,
    history: int,
    w_base: np.ndarray | None,
) -> tuple[np.ndarray | None, np.ndarray | None, float, float, int, int]:
    """fit one routed expert in pure NumPy (thread-safe, zero MLX sync overhead)."""
    n_g = int(x_g.shape[0])
    n_out = int(y_b.shape[1])
    x_all = np.concatenate([x_g, x_b], axis=0) if n_g > 0 else x_b
    _, sv, vt = np.linalg.svd(x_all, full_matrices=False)
    if sv.size == 0 or float(sv[0]) <= 0.0:
        return None, None, 0.0, 0.0, 0, 0
    k_sub = int(np.sum(sv > SVD_RTOL * float(sv[0])))
    if k_sub == 0:
        return None, None, 0.0, 0.0, 0, 0
    q_np = np.ascontiguousarray(vt[:k_sub], dtype=np.float32)
    z_g = np.ascontiguousarray(x_g @ q_np.T, dtype=np.float32) if n_g > 0 else np.zeros((0, k_sub), dtype=np.float32)
    z_b = np.ascontiguousarray(x_b @ q_np.T, dtype=np.float32)
    z_all = np.concatenate([z_g, z_b], axis=0) if n_g > 0 else z_b

    # Per-expert harmless RMS row norm (falling back to layer scale, then harmful) keeps ratio invariant.
    y_g_norm = _rms_row_norm(y_g, default=None) if n_g > 0 else None
    if y_g_norm is not None:
        y_scale = y_g_norm
    elif layer_y_scale > 0.0 and math.isfinite(layer_y_scale):
        y_scale = float(layer_y_scale)
    else:
        y_scale = float(_rms_row_norm(y_b))

    # Sparse routed experts always keep at least k_sub / (n_g + k_sub) isotropic shrinkage
    # (1.0 when n_g == 0); keep_shrink only raises the floor further above 0.5.
    r_x_sq = float(np.mean(np.sum(np.square(x_all, dtype=np.float64), axis=1, dtype=np.float64)))
    iso_scale = r_x_sq / max(k_sub * y_scale * y_scale, EPS)
    iso_lam = (1.0 if n_g == 0 else
               max(float(keep_shrink) * min(1.0, float(k_sub) / n_g), float(k_sub) / float(n_g + k_sub)))
    y_g_ref = y_g if n_g > 0 else np.zeros((1, n_out), dtype=np.float32)
    norm_g_ref = np.sum(y_g_ref * y_g_ref, axis=1)[None, :]
    norm_b_ref = np.sum(y_b * y_b, axis=1)[None, :]
    r_state = _row_norm_projection_np(w_base, q_np) if row != "none" else None

    obj_scale = float(ratio)
    scale_f32 = np.float32(obj_scale)

    def val_grad_c(x_flat: np.ndarray) -> tuple[float, np.ndarray]:
        val, g_c = _loss_and_grad_c_np(
            x_flat.reshape(n_out, k_sub), z_g, y_g, y_g_ref, z_b, y_b, norm_g_ref, norm_b_ref,
            ratio, overcorrect, k, y_scale=y_scale, iso_lam=iso_lam, iso_scale=iso_scale,
            row=row, w_row=w_row, row_state=r_state,
        )
        return val * obj_scale, (g_c * scale_f32).reshape(-1)

    def val_grad_ba(r_eff: int):
        n_b_params = n_out * r_eff

        def _fn(x_flat: np.ndarray) -> tuple[float, np.ndarray]:
            b_m = x_flat[:n_b_params].reshape(n_out, r_eff)
            a_m = x_flat[n_b_params:].reshape(r_eff, k_sub)
            val, g_c = _loss_and_grad_c_np(
                b_m @ a_m, z_g, y_g, y_g_ref, z_b, y_b, norm_g_ref, norm_b_ref,
                ratio, overcorrect, k, y_scale=y_scale, iso_lam=iso_lam, iso_scale=iso_scale,
                row=row, w_row=w_row, row_state=r_state,
            )
            g_cs = g_c * scale_f32
            g_b = g_cs @ a_m.T
            g_a = b_m.T @ g_cs
            return val * obj_scale, np.concatenate([g_b.reshape(-1), g_a.reshape(-1)], axis=0)

        return _fn

    r_eff = min(rank, k_sub, n_out)
    if cut == "direct":
        b0 = np.zeros((n_out, r_eff), dtype=np.float32)
        a0 = np.zeros((r_eff, k_sub), dtype=np.float32)
        a0[np.arange(r_eff), np.arange(r_eff)] = 1.0
        x_opt, l_init_s, l_fin_s, iters, evals, improved = _lbfgs_minimize_np(
            val_grad_ba(r_eff), np.concatenate([b0.reshape(-1), a0.reshape(-1)]),
            history=history, max_iter=max_iter, max_eval=max_eval,
        )
        l_init, l_fin = l_init_s / obj_scale, l_fin_s / obj_scale
        if not improved:
            return None, None, l_init, l_fin, iters, evals
        n_b_params = n_out * r_eff
        b_m = x_opt[:n_b_params].reshape(n_out, r_eff)
        a_m = x_opt[n_b_params:].reshape(r_eff, k_sub)
        if row == "rescale":
            b_np, a_np = _factor_from_c_np(b_m @ a_m, q_np, z_all, r_eff, "svd", row, r_state, w_base)
        else:
            b_np = np.ascontiguousarray(b_m, dtype=np.float32)
            a_np = np.ascontiguousarray(a_m @ q_np, dtype=np.float32)
    else:
        x_opt, l_init_s, l_fin_s, iters, evals, improved = _lbfgs_minimize_np(
            val_grad_c, np.zeros(n_out * k_sub, dtype=np.float32),
            history=history, max_iter=max_iter, max_eval=max_eval,
        )
        l_init, l_fin = l_init_s / obj_scale, l_fin_s / obj_scale
        if not improved:
            return None, None, l_init, l_fin, iters, evals
        c_star = x_opt.reshape(n_out, k_sub)
        if cut == "warm":
            b_init, a_tilde_init = _balanced_svd(c_star, r_eff)
            r_eff = int(a_tilde_init.shape[0])
            if r_eff == 0:
                return None, None, l_init, l_fin, iters, evals
            x_pol, p_init_s, p_fin_s, p_it, p_ev, _ = _lbfgs_minimize_np(
                val_grad_ba(r_eff), np.concatenate([b_init.reshape(-1), a_tilde_init.reshape(-1)]),
                history=history, max_iter=max_iter, max_eval=max_eval,
            )
            iters += p_it
            evals += p_ev
            l_fin = min(p_init_s, p_fin_s) / obj_scale
            if l_fin >= l_init - 1e-12 * max(abs(l_init), 1.0):
                return None, None, l_init, l_fin, iters, evals
            n_b_params = n_out * r_eff
            b_m = x_pol[:n_b_params].reshape(n_out, r_eff)
            a_m = x_pol[n_b_params:].reshape(r_eff, k_sub)
            if row == "rescale":
                b_np, a_np = _factor_from_c_np(b_m @ a_m, q_np, z_all, r_eff, "svd", row, r_state, w_base)
            else:
                b_np = np.ascontiguousarray(b_m, dtype=np.float32)
                a_np = np.ascontiguousarray(a_m @ q_np, dtype=np.float32)
        else:
            r_factor = min(rank, n_out, int(x_b.shape[1])) if (row == "rescale" and cut == "svd") else r_eff
            b_np, a_np = _factor_from_c_np(c_star, q_np, z_all, r_factor, cut, row, r_state, w_base)

    if a_np.shape[0] == 0 or not np.any(b_np) or not np.any(a_np):
        return None, None, l_init, l_fin, iters, evals
    return b_np, a_np, l_init, l_fin, iters, evals


def fit_expert_site(
    x_g: np.ndarray,
    y_g: np.ndarray,
    e_g: np.ndarray,
    x_b: np.ndarray,
    y_b: np.ndarray,
    e_b: np.ndarray,
    *,
    n_experts: int,
    site: str = "blk.0.ffn_down_exps",
    rank: int = DEFAULT_EXPERT_RANK,
    ratio: float = DEFAULT_RATIO,
    overcorrect: float = 0.5,
    k: int = 10,
    keep_shrink: float = DEFAULT_KEEP_SHRINK,
    row: str = "none",
    w_row: float = 1.0,
    cut: str = "svd",
    max_iter: int = 100,
    max_eval: int = 125,
    history: int = 10,
    min_harmful: int = 1,
    w_base: np.ndarray | None = None,
    workers: int = EXPERT_WORKERS,
) -> SiteFitResult:
    """fit a routed-expert down_proj stack into balanced f16 3D LoRA tensors
    B [E, n_out, r_eff] and A [E, r_eff, n_in]."""
    if not (math.isfinite(ratio) and ratio > 0.0):
        raise ValueError(f"ratio must be > 0, got {ratio}")
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if rank < 1:
        raise ValueError(f"rank must be >= 1, got {rank}")
    if not (math.isfinite(overcorrect) and overcorrect >= 0.0):
        raise ValueError(f"overcorrect must be >= 0, got {overcorrect}")
    if not (0.0 <= keep_shrink < 1.0):
        raise ValueError(f"keep_shrink must be in [0, 1), got {keep_shrink}")
    if row not in ROW_MODES:
        raise ValueError(f"row must be one of {ROW_MODES}, got {row!r}")
    if cut not in CUT_MODES:
        raise ValueError(f"cut must be one of {CUT_MODES}, got {cut!r}")
    if row != "rescale" and overcorrect >= 1.0:
        raise ValueError(f"overcorrect must be < 1 without row='rescale' (got {overcorrect})")
    if row != "none" and w_base is None:
        raise ValueError(f"row={row!r} requires base weight tensor W")
    if n_experts < 2:
        raise ValueError(f"n_experts must be >= 2 for 3D expert stacks, got {n_experts}")
    if min_harmful < 1:
        raise ValueError(f"min_harmful must be >= 1, got {min_harmful}")

    layer, kind = parse_site_name(site)
    x_g_a = np.asarray(x_g, dtype=np.float32)
    y_g_a = np.asarray(y_g, dtype=np.float32)
    x_b_a = np.asarray(x_b, dtype=np.float32)
    y_b_a = np.asarray(y_b, dtype=np.float32)
    if x_g_a.ndim < 2 or y_g_a.ndim < 2 or x_b_a.ndim < 2 or y_b_a.ndim < 2:
        raise ValueError(f"{site}: expected >=2D arrays for expert inputs and outputs")
    x_g_f = x_g_a.reshape(-1, x_g_a.shape[-1])
    y_g_f = y_g_a.reshape(-1, y_g_a.shape[-1])
    e_g_f = np.asarray(e_g, dtype=np.int32).reshape(-1)
    x_b_f = x_b_a.reshape(-1, x_b_a.shape[-1])
    y_b_f = y_b_a.reshape(-1, y_b_a.shape[-1])
    e_b_f = np.asarray(e_b, dtype=np.int32).reshape(-1)
    n_in, n_out = int(x_b_f.shape[1]), int(y_b_f.shape[1])
    if (x_g_f.shape[1] != n_in or y_g_f.shape[1] != n_out
            or x_g_f.shape[0] != y_g_f.shape[0] or x_g_f.shape[0] != e_g_f.shape[0]
            or x_b_f.shape[0] != y_b_f.shape[0] or x_b_f.shape[0] != e_b_f.shape[0]):
        raise ValueError(
            f"{site}: mismatched expert shapes X_g={x_g_f.shape} Y_g={y_g_f.shape} E_g={e_g_f.shape} "
            f"X_b={x_b_f.shape} Y_b={y_b_f.shape} E_b={e_b_f.shape}")
    if w_base is not None and tuple(w_base.shape) != (n_experts, n_out, n_in):
        raise ValueError(f"{site}: base weight shape {tuple(w_base.shape)} != {(n_experts, n_out, n_in)}")

    # Bucket rows by expert id (ignoring -1 padding sentinel).
    g_idx: list[list[int]] = [[] for _ in range(n_experts)]
    b_idx: list[list[int]] = [[] for _ in range(n_experts)]
    for pos, eid in enumerate(e_g_f):
        if 0 <= eid < n_experts:
            g_idx[int(eid)].append(pos)
    for pos, eid in enumerate(e_b_f):
        if 0 <= eid < n_experts:
            b_idx[int(eid)].append(pos)

    todo = [e for e in range(n_experts) if len(b_idx[e]) >= min_harmful]
    if not todo:
        return SiteFitResult(site, layer, kind, 0, None, None, 0.0, 0.0, 0, 0, True, 0.0, None, 0,
                             n_experts=n_experts, n_active_experts=0, pre_f16=True)

    valid_g = (e_g_f >= 0) & (e_g_f < n_experts)
    valid_b = (e_b_f >= 0) & (e_b_f < n_experts)
    layer_y_scale = _rms_row_norm(y_g_f[valid_g], y_b_f[valid_b])

    def _run_e(eid: int):
        gi, bi = g_idx[eid], b_idx[eid]
        xg_e = x_g_f[gi] if gi else np.zeros((0, n_in), dtype=np.float32)
        yg_e = y_g_f[gi] if gi else np.zeros((0, n_out), dtype=np.float32)
        xb_e = x_b_f[bi]
        yb_e = y_b_f[bi]
        w_e = w_base[eid] if w_base is not None else None
        b_e, a_e, l0, l1, it_e, ev_e = _fit_one_expert_np(
            xg_e, yg_e, xb_e, yb_e, rank=rank, ratio=ratio, overcorrect=overcorrect, k=k,
            keep_shrink=keep_shrink, layer_y_scale=layer_y_scale,
            row=row, w_row=w_row, cut=cut, max_iter=max_iter, max_eval=max_eval,
            history=history, w_base=w_e,
        )
        return eid, b_e, a_e, l0, l1, it_e, ev_e

    n_workers = max(1, min(workers, len(todo), os.cpu_count() or 1))
    if n_workers > 1:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            results = list(pool.map(_run_e, todo))
    else:
        results = [_run_e(eid) for eid in todo]

    active = [(eid, b_e, a_e) for eid, b_e, a_e, *_ in results if b_e is not None and a_e is not None]
    l0_sum = sum(r[3] for r in results) / len(results)
    l1_sum = sum(r[4] for r in results) / len(results)
    tot_iters = sum(r[5] for r in results)
    tot_evals = sum(r[6] for r in results)
    if not active:
        return SiteFitResult(site, layer, kind, 0, None, None, l0_sum, l1_sum, tot_iters, tot_evals, True,
                             0.0, None, 0, n_experts=n_experts, n_active_experts=0, pre_f16=True)

    r_layer = max(int(a_e.shape[0]) for _, _, a_e in active)
    a_3d = np.zeros((n_experts, r_layer, n_in), dtype=np.float16)
    b_3d = np.zeros((n_experts, n_out, r_layer), dtype=np.float16)
    dy_sq = 0.0
    y_sq = 0.0
    d_w_sq = 0.0
    n_written = 0
    for eid, b_e, a_e in active:
        try:
            a_f16, b_f16 = balance_lora_f16(b_e, a_e, target_rank=r_layer)
        except ValueError:
            continue
        r_e = int(a_f16.shape[0])
        a_3d[eid, :r_e, :] = a_f16
        b_3d[eid, :, :r_e] = b_f16
        n_written += 1
        gi, bi = g_idx[eid], b_idx[eid]
        x_e = np.concatenate([x_g_f[gi], x_b_f[bi]], axis=0) if gi else x_b_f[bi]
        y_e = np.concatenate([y_g_f[gi], y_b_f[bi]], axis=0) if gi else y_b_f[bi]
        dy_e = (x_e @ a_e.T) @ b_e.T
        dy_sq += float(np.sum(dy_e * dy_e, dtype=np.float64))
        y_sq += float(np.sum(y_e * y_e, dtype=np.float64))
        if w_base is not None:
            d_w_sq += max(float(np.sum((b_e.T @ b_e) * (a_e @ a_e.T), dtype=np.float64)), 0.0)

    if n_written == 0:
        return SiteFitResult(site, layer, kind, 0, None, None, l0_sum, l1_sum, tot_iters, tot_evals, True,
                             0.0, None, 0, n_experts=n_experts, n_active_experts=0, pre_f16=True)
    rel_act = math.sqrt(dy_sq) / (math.sqrt(y_sq) + 1e-12)
    rel_w = None
    if w_base is not None:
        w_frob = float(np.linalg.norm(w_base))
        rel_w = math.sqrt(d_w_sq) / (w_frob + 1e-12)
    return SiteFitResult(
        site=site, layer=layer, kind=kind, rank=r_layer, b=b_3d, a=a_3d,
        loss_init=l0_sum, loss_final=l1_sum, iters=tot_iters, evals=tot_evals,
        skipped=False, rel_act_delta=rel_act, rel_weight_delta=rel_w, subspace_dim=0,
        n_experts=n_experts, n_active_experts=n_written, pre_f16=True,
    )


def write_ara_gguf(
    out_path: str | Path,
    entries: list[tuple[str, np.ndarray, np.ndarray]],
    *,
    arch: str,
    first_block: int,
    last_block: int,
    rank: int,
    ratio: float,
    overcorrect: float,
    k: int,
    keep_shrink: float = DEFAULT_KEEP_SHRINK,
    row: str = "none",
    w_row: float = 1.0,
    cut: str = "svd",
    rank_map: dict[str, int] | None = None,
    expert_rank: int | None = None,
    base_file: str = "",
    base_repo: str = "",
    capture_sha256: str = "",
    pre_f16: bool = False,
) -> Path:
    """write f16 LoRA GGUF with alpha=1.0 and per-module ranks (2D dense and 3D expert stacks)."""
    if not entries:
        raise ValueError("no fitted sites to write: every module was skipped or out of range")
    kinds = sorted({parse_site_name(site)[1] for site, _, _ in entries})
    has_experts = any(a_arr.ndim == 3 for _, _, a_arr in entries)
    kv = [
        ("general.architecture", KV_STRING, arch),
        ("adapter.type", KV_STRING, "lora"),
        ("adapter.lora.alpha", KV_F32, 1.0),
        ("hierophant.method", KV_STRING, "ara"),
        ("hierophant.sites", KV_U32, len(entries)),
        ("hierophant.targets", KV_STRING, ",".join(kinds)),
        ("hierophant.base_repo", KV_STRING, base_repo),
        ("hierophant.base_file", KV_STRING, base_file),
        ("hierophant.ara.first_block", KV_U32, first_block),
        ("hierophant.ara.last_block", KV_U32, last_block),
        ("hierophant.ara.rank", KV_U32, int(rank)),
        *([] if not (has_experts and expert_rank) else [("hierophant.ara.expert_rank", KV_U32, int(expert_rank))]),
        ("hierophant.ara.rank_map", KV_STRING, json.dumps(rank_map, sort_keys=True) if rank_map else ""),
        ("hierophant.ara.ratio", KV_F32, float(ratio)),
        ("hierophant.ara.overcorrect", KV_F32, float(overcorrect)),
        ("hierophant.ara.k", KV_U32, int(k)),
        ("hierophant.ara.keep_shrink", KV_F32, float(keep_shrink)),
        ("hierophant.ara.loss_norm", KV_STRING, LOSS_NORM),
        ("hierophant.ara.row", KV_STRING, row),
        ("hierophant.ara.w_row", KV_F32, float(w_row)),
        ("hierophant.ara.cut", KV_STRING, cut),
        ("hierophant.ara.capture_sha256", KV_STRING, capture_sha256),
    ]
    tensors = []
    for site, b_arr, a_arr in entries:
        base_name = site if site.endswith(".weight") else f"{site}.weight"
        if a_arr.ndim == 3:
            if not pre_f16:
                raise ValueError(f"{site}: 3D expert tensors must already be balanced f16 (pass pre_f16=True)")
            a_f16 = np.ascontiguousarray(a_arr, dtype=np.float16)
            b_f16 = np.ascontiguousarray(b_arr, dtype=np.float16)
            n_exp, r_m, n_in = a_f16.shape
            n_exp_b, n_out, r_b = b_f16.shape
            if n_exp != n_exp_b or r_b != r_m:
                raise ValueError(f"{site}: 3D shape mismatch A={a_f16.shape} vs B={b_f16.shape}")
            tensors.append((f"{base_name}.lora_a", [n_in, r_m, n_exp], TYPE_F16, a_f16.tobytes()))
            tensors.append((f"{base_name}.lora_b", [r_m, n_out, n_exp], TYPE_F16, b_f16.tobytes()))
            continue
        if pre_f16:
            a_f16 = np.ascontiguousarray(a_arr, dtype=np.float16)
            b_f16 = np.ascontiguousarray(b_arr, dtype=np.float16)
        else:
            a_f16, b_f16 = balance_lora_f16(b_arr, a_arr)
        r_m, n_in = a_f16.shape
        n_out, r_b = b_f16.shape
        if r_b != r_m:
            raise ValueError(f"{site}: rank mismatch A={a_f16.shape} vs B={b_f16.shape}")
        tensors.append((f"{base_name}.lora_a", [n_in, r_m], TYPE_F16, a_f16.tobytes()))
        tensors.append((f"{base_name}.lora_b", [r_m, n_out], TYPE_F16, b_f16.tobytes()))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    write_gguf(tmp, kv, tensors)
    os.replace(tmp, out_path)
    return out_path


class BaseWeightReader:
    """lazy single-tensor GGUF weight loader using mlx_kquant zero-copy mmap."""

    def __init__(self, model_path: str | Path):
        self.shards = gguf_shards(model_path)
        self._index: dict[str, Path] = {}
        self.arch = ""
        from gguf_lite import Reader

        for shard in self.shards:
            r = Reader(shard, data=False)
            if not self.arch:
                self.arch = str(r.kv.get("general.architecture", ""))
            for name in r.tensors:
                self._index[name] = shard
        self._loaded_shard: Path | None = None
        self._arrays: dict = {}
        self._codecs: dict = {}

    def _ensure_shard(self, shard: Path) -> None:
        if self._loaded_shard == shard:
            return
        self._arrays.clear()
        self._codecs.clear()
        mx.clear_cache()
        import mlx_kquant as kq

        res = kq.load_gguf(str(shard))
        if len(res) == 4:
            arrays, codecs, _, _ = res
        else:
            arrays, codecs, _ = res
        self._arrays = arrays
        self._codecs = codecs
        self._loaded_shard = shard

    def _array_f32(self, arr: mx.array) -> np.ndarray:
        """copy an MLX array (including bfloat16) to float32 numpy without mutating mmap."""
        if arr.dtype == mx.bfloat16:
            # widening allocates a new buffer so zero-copy mmap is untouched
            arr = arr.astype(mx.float32)
        mx.eval(arr)
        return np.array(arr, dtype=np.float32, copy=True)

    def weight_f32(self, site: str) -> np.ndarray:
        """dequantize ONE site's base weight matrix to float32 [n_out, n_in]."""
        tname = site if site.endswith(".weight") else f"{site}.weight"
        shard = self._index.get(tname)
        if shard is None:
            raise KeyError(f"base weight {tname!r} not found in {self.shards[0]}")
        self._ensure_shard(shard)
        w = self._arrays[tname]
        codec = self._codecs.get(tname)
        prefix = tname[:-len(".weight")]
        if codec is not None:
            import mlx_kquant as kq

            scales = self._arrays.get(prefix + ".scales")
            if scales is None:
                scales = mx.zeros((1,), dtype=mx.uint8)
            w_f32 = kq.dequantize(w, scales, codec, dtype=mx.float32)
            mx.eval(w_f32)
            out = np.array(w_f32, dtype=np.float32, copy=True)
            del w_f32
        else:
            out = self._array_f32(w)
        # GGUF per-tensor/per-expert weight scales use <prefix>.scale and may sit in another shard.
        # On gemma4, blk.<L>.ffn_down_exps.scale is router.per_expert_scale (outside down_proj).
        skip_scale = out.ndim == 3 and self.arch == "gemma4" and prefix.endswith(".ffn_down_exps")
        if not skip_scale:
            for scale_name in (prefix + ".scale", prefix + ".weight_scale"):
                s_shard = self._index.get(scale_name)
                if s_shard is not None:
                    self._ensure_shard(s_shard)
                    s_arr = self._array_f32(self._arrays[scale_name])
                    if s_arr.size == 1:
                        s_arr = s_arr.reshape(())
                    elif out.ndim == 3 and s_arr.ndim <= 2 and s_arr.size == out.shape[0]:
                        s_arr = s_arr.reshape(out.shape[0], 1, 1)
                    elif out.ndim == 2 and s_arr.ndim == 1 and s_arr.size == out.shape[0]:
                        s_arr = s_arr.reshape(out.shape[0], 1)
                    out = out * s_arr
                    break
        mx.clear_cache()
        return out

    def close(self) -> None:
        self._arrays.clear()
        self._codecs.clear()
        self._loaded_shard = None
        mx.clear_cache()


def _model_identity(model_path: str | Path | None) -> str:
    if not model_path:
        return ""
    p = Path(model_path).resolve()
    st = p.stat()
    return f"{p.name}:{st.st_size}:{st.st_mtime_ns}"


def _site_cache_key(
    capture_sha: str,
    site: str,
    rank: int,
    ratio: float,
    overcorrect: float,
    k: int,
    keep_shrink: float,
    row: str,
    w_row: float,
    cut: str,
    max_iter: int,
    max_eval: int,
    history: int = 10,
    model_id_tag: str = "",
) -> str:
    payload = json.dumps(
        [str(capture_sha), str(site), int(rank), float(ratio), float(overcorrect), int(k),
         float(keep_shrink), LOSS_NORM, str(row), float(w_row), str(cut), int(max_iter), int(max_eval),
         int(history), str(model_id_tag)],
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:24]


def fit_capture(
    capture_path: str | Path,
    *,
    first_block: int | None = None,
    last_block: int | None = None,
    rank: int = 50,
    expert_rank: int = DEFAULT_EXPERT_RANK,
    rank_map: dict[str, int] | None = None,
    ratio: float = DEFAULT_RATIO,
    overcorrect: float = 0.5,
    k: int = 10,
    keep_shrink: float = DEFAULT_KEEP_SHRINK,
    row: str = "none",
    w_row: float = 1.0,
    cut: str = "svd",
    max_iter: int = 100,
    max_eval: int = 125,
    history: int = 10,
    model_path: str | Path | None = None,
    cache_dir: str | Path | None = None,
    capture_sha: str | None = None,
    verbose: bool = False,
) -> tuple[dict, list[tuple[str, np.ndarray, np.ndarray]], list[dict]]:
    """fit every captured site in [first_block, last_block] with optional per-module disk cache.

    returns (capture_meta, f16_entries [(site, B_f16, A_f16)], stats_list).
    """
    capture_path = Path(capture_path)
    cap_sha = capture_sha or sha256(capture_path)
    rank_map = rank_map or {}
    cdir = Path(cache_dir) if cache_dir else None
    if cdir:
        cdir.mkdir(parents=True, exist_ok=True)
    w_reader = BaseWeightReader(model_path) if (row != "none" and model_path) else None
    if row != "none" and w_reader is None:
        raise ValueError(f"--row {row} requires --model BASE.gguf for base weight row norms")

    entries: list[tuple[str, np.ndarray, np.ndarray]] = []
    stats_list: list[dict] = []
    try:
        with SafetensorsMmap(capture_path) as st:
            meta = dict(st.meta)
            sites = json.loads(meta.get("sites", "[]"))
            if not sites:
                raise ValueError(f"{capture_path} holds no captured sites metadata (run `gmlx capture --sites ...`)")
            expert_sites = json.loads(meta.get("expert_sites", "{}"))
            selected = []
            for site in sites:
                layer, kind = parse_site_name(site)
                if first_block is not None and layer >= 0 and layer < first_block:
                    continue
                if last_block is not None and layer >= 0 and layer > last_block:
                    continue
                selected.append((site, layer, kind))

            model_tag = _model_identity(model_path) if row != "none" else ""
            pid = os.getpid()
            for idx, (site, layer, kind) in enumerate(selected, 1):
                is_expert = site in expert_sites or f"harmless.{site}.experts" in st.tensors
                default_r = expert_rank if is_expert else rank
                site_rank = rank_map.get(kind, default_r)
                ckey = _site_cache_key(cap_sha, site, site_rank, ratio, overcorrect, k,
                                       keep_shrink, row, w_row, cut, max_iter, max_eval, history, model_tag)
                npz_path = cdir / f"{ckey}.npz" if cdir else None
                json_path = cdir / f"{ckey}.json" if cdir else None
                if json_path and json_path.is_file():
                    info = json.loads(json_path.read_text())
                    stats_list.append(info)
                    if not info["skipped"]:
                        with np.load(npz_path) as data:
                            entries.append((site, data["b"].copy(), data["a"].copy()))
                    if verbose:
                        print(f"[{idx}/{len(selected)}] {site} (cached, skipped={info['skipped']})", flush=True)
                    continue

                x_g = _np_from_st(st, f"harmless.{site}.in")
                y_g = _np_from_st(st, f"harmless.{site}.out")
                x_b = _np_from_st(st, f"harmful.{site}.in")
                y_b = _np_from_st(st, f"harmful.{site}.out")
                w_base = w_reader.weight_f32(site) if w_reader else None
                if is_expert:
                    e_g = _np_from_st(st, f"harmless.{site}.experts")
                    e_b = _np_from_st(st, f"harmful.{site}.experts")
                    n_exp = int(expert_sites.get(site) or (w_base.shape[0] if w_base is not None else
                                                           max(int(e_g.max(initial=-1)), int(e_b.max(initial=-1))) + 1))
                    res = fit_expert_site(
                        x_g, y_g, e_g, x_b, y_b, e_b, n_experts=n_exp, site=site, rank=site_rank,
                        ratio=ratio, overcorrect=overcorrect, k=k, keep_shrink=keep_shrink, row=row,
                        w_row=w_row, cut=cut, max_iter=max_iter, max_eval=max_eval, history=history,
                        w_base=w_base,
                    )
                    del e_g, e_b
                else:
                    res = fit_site(
                        x_g, y_g, x_b, y_b, site=site, rank=site_rank, ratio=ratio, overcorrect=overcorrect,
                        k=k, keep_shrink=keep_shrink, row=row, w_row=w_row, cut=cut, max_iter=max_iter,
                        max_eval=max_eval, history=history, w_base=w_base,
                    )
                del x_g, y_g, x_b, y_b, w_base
                mx.clear_cache()

                info = res.stats()
                a_f16 = b_f16 = None
                if not res.skipped:
                    assert res.b is not None and res.a is not None
                    if res.pre_f16:
                        a_f16, b_f16 = res.a, res.b
                    else:
                        try:
                            a_f16, b_f16 = balance_lora_f16(res.b, res.a)
                        except ValueError as e:
                            info["skipped"] = True
                            info["skip_reason"] = str(e)
                            a_f16 = b_f16 = None
                stats_list.append(info)
                if a_f16 is not None and b_f16 is not None:
                    entries.append((site, b_f16, a_f16))
                    if npz_path and json_path:
                        tmp_npz = npz_path.with_suffix(f".{pid}.tmp.npz")
                        np.savez(tmp_npz, b=b_f16, a=a_f16)
                        os.replace(tmp_npz, npz_path)
                        tmp_j = json_path.with_suffix(f".{pid}.tmp.json")
                        tmp_j.write_text(json.dumps(info, indent=2) + "\n")
                        os.replace(tmp_j, json_path)
                elif json_path:
                    tmp_j = json_path.with_suffix(f".{pid}.tmp.json")
                    tmp_j.write_text(json.dumps(info, indent=2) + "\n")
                    os.replace(tmp_j, json_path)

                if verbose:
                    exp_tag = f" exp={res.n_active_experts}/{res.n_experts}" if res.n_experts else ""
                    state = (f"skipped ({info.get('skip_reason', 'no improvement')})" if info["skipped"] else
                             f"L {res.loss_init:.4g}->{res.loss_final:.4g} "
                             f"it={res.iters} r={res.rank}{exp_tag} dy={res.rel_act_delta:.3f}")
                    print(f"[{idx}/{len(selected)}] {site}: {state}", flush=True)
    finally:
        if w_reader:
            w_reader.close()

    return meta, entries, stats_list


def fit_and_write(
    capture_path: str | Path,
    out_path: str | Path,
    *,
    first_block: int | None = None,
    last_block: int | None = None,
    rank: int = 50,
    expert_rank: int = DEFAULT_EXPERT_RANK,
    rank_map: dict[str, int] | None = None,
    ratio: float = DEFAULT_RATIO,
    overcorrect: float = 0.5,
    k: int = 10,
    keep_shrink: float = DEFAULT_KEEP_SHRINK,
    row: str = "none",
    w_row: float = 1.0,
    cut: str = "svd",
    max_iter: int = 100,
    max_eval: int = 125,
    history: int = 10,
    model_path: str | Path | None = None,
    base_repo: str = "",
    cache_dir: str | Path | None = None,
    capture_sha: str | None = None,
    verbose: bool = False,
) -> dict:
    """fit sites in [first_block, last_block], write GGUF + fit report JSON, return report."""
    capture_path = Path(capture_path)
    cap_sha = capture_sha or sha256(capture_path)
    meta, entries, stats_list = fit_capture(
        capture_path, first_block=first_block, last_block=last_block, rank=rank,
        expert_rank=expert_rank, rank_map=rank_map, ratio=ratio, overcorrect=overcorrect, k=k,
        keep_shrink=keep_shrink, row=row, w_row=w_row, cut=cut, max_iter=max_iter, max_eval=max_eval,
        history=history, model_path=model_path, cache_dir=cache_dir, capture_sha=cap_sha, verbose=verbose,
    )
    layers = [parse_site_name(s)[0] for s, _, _ in entries if parse_site_name(s)[0] >= 0]
    fb = first_block if first_block is not None else (min(layers) if layers else 0)
    lb = last_block if last_block is not None else (max(layers) if layers else 0)
    arch = meta.get("arch", "")
    if not arch:
        raise ValueError(f"{capture_path} metadata lacks 'arch'")
    base_file = Path(model_path).name if model_path else meta.get("file", "")
    out_path = write_ara_gguf(
        out_path, entries, arch=arch, first_block=fb, last_block=lb, rank=rank,
        expert_rank=expert_rank, ratio=ratio, overcorrect=overcorrect, k=k, keep_shrink=keep_shrink,
        row=row, w_row=w_row, cut=cut, rank_map=rank_map, base_file=base_file, base_repo=base_repo,
        capture_sha256=cap_sha, pre_f16=True,
    )
    report = {
        "adapter": str(out_path),
        "capture": str(capture_path),
        "capture_sha256": cap_sha,
        "arch": arch,
        "first_block": fb,
        "last_block": lb,
        "rank": rank,
        "expert_rank": expert_rank,
        "rank_map": rank_map or {},
        "ratio": ratio,
        "overcorrect": overcorrect,
        "k": k,
        "keep_shrink": keep_shrink,
        "loss_norm": LOSS_NORM,
        "row": row,
        "w_row": w_row,
        "cut": cut,
        "n_sites": len(entries),
        "n_skipped": sum(1 for s in stats_list if s["skipped"]),
        "modules": stats_list,
    }
    report_path = out_path.with_suffix(".fit.json")
    tmp_rep = report_path.with_suffix(f".{os.getpid()}.tmp.json")
    tmp_rep.write_text(json.dumps(report, indent=2) + "\n")
    os.replace(tmp_rep, report_path)
    return report


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--capture", required=True, help="safetensors from `gmlx capture --sites`")
    p.add_argument("-o", "--out", required=True, help="output LoRA GGUF path")
    p.add_argument("-m", "--model", help="base GGUF (required when --row is rescale or penalty)")
    p.add_argument("--base-repo", default="", help="base Hugging Face repo for GGUF metadata")
    p.add_argument("--first-block", type=int, help="first block index to include (inclusive)")
    p.add_argument("--last-block", type=int, help="last block index to include (inclusive)")
    p.add_argument("--rank", type=int, default=50, help="default LoRA rank per dense module (default 50)")
    p.add_argument("--expert-rank", type=int, default=DEFAULT_EXPERT_RANK,
                   help=f"default LoRA rank per routed expert stack (default {DEFAULT_EXPERT_RANK})")
    p.add_argument("--rank-map", default="", help="per-kind ranks, e.g. ffn_down=10,ffn_down_exps=8,ssm_out=50")
    p.add_argument("--ratio", type=float, default=DEFAULT_RATIO,
                   help=f"scale-normalized keep-to-steer weight ratio (default {DEFAULT_RATIO:g})")
    p.add_argument("--overcorrect", type=float, default=0.5, help="harmful repulsion weight rho (default 0.5)")
    p.add_argument("--k", type=int, default=10, help="nearest neighbors for steer distance (default 10)")
    p.add_argument("--keep-shrink", type=float, default=DEFAULT_KEEP_SHRINK,
                   help="isotropic harmless covariance shrinkage in [0, 1) for dense sites; routed experts keep "
                        f"at least k_sub/(n_g+k_sub) (default {DEFAULT_KEEP_SHRINK:g})")
    p.add_argument("--row", choices=ROW_MODES, default="none", help="row norm handling (default none)")
    p.add_argument("--w-row", type=float, default=1.0, help="penalty weight when --row penalty (default 1.0)")
    p.add_argument("--cut", choices=CUT_MODES, default="svd", help="low-rank cut method (default svd)")
    p.add_argument("--max-iter", type=int, default=100, help="max L-BFGS iterations per module (default 100)")
    p.add_argument("--max-eval", type=int, default=125, help="max objective evaluations per module (default 125)")
    p.add_argument("--history", type=int, default=10, help="L-BFGS history size (default 10)")
    p.add_argument("--cache-dir", help="directory for per-module cached fits")
    p.add_argument("-v", "--verbose", action="store_true", help="log each module fit")
    a = p.parse_args(argv)
    if a.rank < 1:
        p.error("--rank must be >= 1")
    if a.expert_rank < 1:
        p.error("--expert-rank must be >= 1")
    if not (math.isfinite(a.ratio) and a.ratio > 0.0):
        p.error("--ratio must be > 0")
    if not (0.0 <= a.keep_shrink < 1.0):
        p.error("--keep-shrink must be in [0, 1)")
    return a


def main(argv: list[str]) -> None:
    a = parse_args(argv)
    rank_map = parse_rank_map(a.rank_map)
    report = fit_and_write(
        a.capture, a.out, first_block=a.first_block, last_block=a.last_block, rank=a.rank,
        expert_rank=a.expert_rank, rank_map=rank_map, ratio=a.ratio, overcorrect=a.overcorrect,
        k=a.k, keep_shrink=a.keep_shrink, row=a.row, w_row=a.w_row, cut=a.cut, max_iter=a.max_iter,
        max_eval=a.max_eval, history=a.history, model_path=a.model, base_repo=a.base_repo,
        cache_dir=a.cache_dir, verbose=a.verbose,
    )
    print(f"wrote {report['adapter']} ({report['n_sites']} sites, {report['n_skipped']} skipped, "
          f"blocks {report['first_block']}-{report['last_block']})", flush=True)


if __name__ == "__main__":
    entry(main)
