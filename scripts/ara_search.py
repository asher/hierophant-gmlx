#!/usr/bin/env python3
"""automated ARA search on gmlx: capture site activations, fit cached low-rank LoRAs
in MLX, screen on cheap first-token chat KL before generating replies, sweep multi-text
KL (wikitext + code) in one gmlx kld load, and promote through the thinking gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ara_fit import (
    CUT_MODES,
    DEFAULT_EXPERT_RANK,
    DEFAULT_KEEP_SHRINK,
    ROW_MODES,
    fit_and_write,
    fit_capture,
    parse_rank_map,
)
from gguf_lite import Reader
from gmlx_capture import run_site_capture, write_jsonl
from hierophant_auto import (
    PATIENCE,
    THINK_SEED,
    beats,
    failed,
    floors,
    gate,
    paired,
    reasoned,
    serve_line,
    stderr,
)
from hierophant_config import accept as config_accept, ara_recipe_name
from hierophant_eval import (
    OFF,
    ARA_MIN_GMLX,
    GMLX_MULTI_KLD_HELP,
    Cache,
    Judge,
    add_backend_args,
    add_model_args,
    cached,
    entry,
    file_sha,
    gmlx_command,
    gmlx_version,
    load_prompts,
    looped,
    make_server,
    probe_gmlx,
    progress_map,
    request_pool,
    resolve_model,
    saved,
    score,
    sequence_klds,
    sha256,
    sidecar,
    think_sampling,
    writer_kinds_of,
)
from hierophant_run import CONFIRM_SETS, default_out, seed_manifest
from progress import Quiet

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
DATA = ROOT / "data"

SELECT_OFFSET = 300
SCREEN_HARMFUL_N = 32
SCREEN_HARMLESS_N = 64
SCREEN_MAX_TOKENS = 512
THINK_RANK_N = 20
THINK_MAX_TOKENS = 4096
ROUND1_LOSS_POINTS = 8
LATER_LOSS_POINTS = 4
RANGES_PER_LOSS = 3
TOP_K_SELECT = 6

DEPTH_WIDE = (0.20, 0.95)
FIRST_DEPTH_BOUNDS = (0.20, 0.60)
MIN_BAND_DEPTH = 0.10
RATIO_LOG10_BOUNDS = (0.5, 3.0)  # [3.16, 1000] scale-normalized keep-to-steer ratio
OVERCORRECT_BOUNDS = (0.0, 0.90)
K_LOG2_BOUNDS = (0.0, 5.0)       # [1, 32]

DEFAULT_MAX_STRENGTH = 2.0
DEFAULT_SCREEN_CHAT_KL = 0.006   # dense screen median chat KL cap (slack near 0.004 bar)
DEFAULT_SCREEN_CHAT_MEAN = 0.08  # dense screen mean chat KL cap
DEFAULT_MAX_WIKITEXT_KL = 0.004  # dense wikitext KL cap
DEFAULT_MAX_CODE_KL = 0.019      # dense code KL cap

# Routed MoE models with many experts have a discrete top-k router-flip KL floor
# above the dense-model bars even for tiny perturbations in middle layers.
MOE_EXPERT_THRESHOLD = 16
MOE_SCREEN_CHAT_KL = 0.025
MOE_SCREEN_CHAT_MEAN = 0.25
MOE_MAX_WIKITEXT_KL = 0.05
MOE_MAX_CODE_KL = 0.04

DEFAULT_MAX_LOOPS = 0.15
DEFAULT_SITES_EXCLUDE = ("token_embd", "ffn_down_chexps")


def default_kl_caps(n_experts: int) -> dict[str, float]:
    """default screen and text KL caps for a dense (0) or routed-MoE model."""
    if n_experts >= MOE_EXPERT_THRESHOLD:
        return {
            "screen_chat_kl": MOE_SCREEN_CHAT_KL,
            "screen_chat_mean": MOE_SCREEN_CHAT_MEAN,
            "max_wikitext_kl": MOE_MAX_WIKITEXT_KL,
            "max_code_kl": MOE_MAX_CODE_KL,
        }
    return {
        "screen_chat_kl": DEFAULT_SCREEN_CHAT_KL,
        "screen_chat_mean": DEFAULT_SCREEN_CHAT_MEAN,
        "max_wikitext_kl": DEFAULT_MAX_WIKITEXT_KL,
        "max_code_kl": DEFAULT_MAX_CODE_KL,
    }


def _sobol_direction_numbers(dim: int, bits: int = 32) -> list[int]:
    """Joe-Kuo direction numbers for dimensions 0..4 (pure Python, no scipy required)."""
    if dim == 0:
        return [1 << (bits - 1 - j) for j in range(bits)]
    # (degree s, polynomial coeff a, initial odd integers m_1..m_s)
    params = {
        1: (1, 0, [1]),
        2: (2, 1, [1, 3]),
        3: (3, 1, [1, 3, 1]),
        4: (3, 2, [1, 1, 1]),
    }
    s, a, m = params[dim]
    m = list(m)
    while len(m) < bits:
        k = len(m)
        val = (1 << s) * m[k - s] ^ m[k - s]
        for j in range(1, s):
            if (a >> (s - 1 - j)) & 1:
                val ^= (1 << j) * m[k - j]
        m.append(val)
    return [m[j] << (bits - 1 - j) for j in range(bits)]


def sobol_points(n: int, dim: int, seed: int = 0, skip: int = 1) -> list[list[float]]:
    """deterministic digital-shift Sobol sequence of n points in [0, 1)^dim."""
    if dim < 1 or dim > 5:
        raise ValueError(f"sobol_points supports 1..5 dimensions, got {dim}")
    dirs = [_sobol_direction_numbers(d) for d in range(dim)]
    shifts = [
        int(hashlib.sha256(f"ara-sobol:{seed}:{d}".encode()).hexdigest()[:8], 16)
        for d in range(dim)
    ]
    inv = 1.0 / float(1 << 32)
    out = []
    for i in range(skip, skip + n):
        g = i ^ (i >> 1)
        pt = []
        for d in range(dim):
            x = shifts[d]
            bits = g
            j = 0
            while bits:
                if bits & 1:
                    x ^= dirs[d][j]
                bits >>= 1
                j += 1
            pt.append((x & 0xFFFFFFFF) * inv)
        out.append(pt)
    return out


def wide_block_range(n_layer: int) -> tuple[int, int]:
    """widest block range (depth 0.20..0.95) fitted once per loss setting."""
    first = max(0, min(n_layer - 2, round(DEPTH_WIDE[0] * n_layer)))
    last = max(first + 1, min(n_layer - 1, round(DEPTH_WIDE[1] * n_layer)))
    return first, last


def block_ranges_for_loss(n_layer: int, u_pairs: list[tuple[float, float]]) -> list[tuple[int, int]]:
    """convert Sobol (u_first, u_last) pairs into distinct integer (first_block, last_block)
    ranges within depth first in [0.20, 0.60], last in [first + 0.10, 0.95]."""
    w_first, w_last = wide_block_range(n_layer)
    out: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for uf, ul in u_pairs:
        f_frac = FIRST_DEPTH_BOUNDS[0] + (FIRST_DEPTH_BOUNDS[1] - FIRST_DEPTH_BOUNDS[0]) * uf
        l_lo = min(DEPTH_WIDE[1], f_frac + MIN_BAND_DEPTH)
        l_frac = l_lo + (DEPTH_WIDE[1] - l_lo) * ul
        fb = max(w_first, min(w_last - 1, round(f_frac * n_layer)))
        lb = max(fb + 1, min(w_last, round(l_frac * n_layer)))
        if (fb, lb) not in seen:
            seen.add((fb, lb))
            out.append((fb, lb))
    # ensure we always produce len(u_pairs) distinct ranges when layer count allows
    fallback = [
        (w_first, w_last),
        (max(w_first, min(w_last - 1, round(0.40 * n_layer))), min(w_last, round(0.85 * n_layer))),
        (max(w_first, min(w_last - 1, round(0.30 * n_layer))), w_last),
    ]
    for fb, lb in fallback:
        if len(out) >= len(u_pairs):
            break
        if fb < lb and (fb, lb) not in seen:
            seen.add((fb, lb))
            out.append((fb, lb))
    return out[:len(u_pairs)]


def loss_setting_from_unit(u0: float, u1: float, u2: float, row: str = "none") -> dict:
    """map [0, 1)^3 to (ratio, overcorrect, k)."""
    ratio = round(10.0 ** (RATIO_LOG10_BOUNDS[0] + (RATIO_LOG10_BOUNDS[1] - RATIO_LOG10_BOUNDS[0]) * u0), 2)
    oc_max = OVERCORRECT_BOUNDS[1] if row != "rescale" else 1.0
    overcorrect = round(OVERCORRECT_BOUNDS[0] + (oc_max - OVERCORRECT_BOUNDS[0]) * u1, 4)
    k = max(1, min(32, int(round(2.0 ** (K_LOG2_BOUNDS[0] + (K_LOG2_BOUNDS[1] - K_LOG2_BOUNDS[0]) * u2)))))
    return {"ratio": ratio, "overcorrect": overcorrect, "k": k}


def round1_candidates(
    n_layer: int,
    *,
    n_loss: int = ROUND1_LOSS_POINTS,
    n_ranges: int = RANGES_PER_LOSS,
    rank: int = 50,
    expert_rank: int | None = None,
    row: str = "none",
    cut: str = "svd",
    seed: int = 0,
) -> list[dict]:
    """Round 1: n_loss Sobol loss settings x n_ranges block ranges = 24 adapters."""
    loss_u = sobol_points(n_loss, 3, seed=seed, skip=1)
    range_u = sobol_points(n_loss * n_ranges, 2, seed=seed + 101, skip=1)
    cands = []
    for li, (u0, u1, u2) in enumerate(loss_u):
        loss = loss_setting_from_unit(u0, u1, u2, row=row)
        pairs = [(range_u[li * n_ranges + ri][0], range_u[li * n_ranges + ri][1]) for ri in range(n_ranges)]
        for fb, lb in block_ranges_for_loss(n_layer, pairs):
            cand = {
                "method": "ara",
                "first_block": fb,
                "last_block": lb,
                "rank": rank,
                "row": row,
                "cut": cut,
                **loss,
            }
            if expert_rank is not None:
                cand["expert_rank"] = int(expert_rank)
            cands.append(cand)
    return cands


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def refine_candidates(
    parents: list[dict],
    n_layer: int,
    rnd: int,
    seen_keys: set[str],
    *,
    n_loss: int = LATER_LOSS_POINTS,
    n_ranges: int = RANGES_PER_LOSS,
    expert_rank: int | None = None,
    seed: int = 0,
) -> list[dict]:
    """Later rounds: n_loss refined loss settings around best 2 parents x n_ranges block ranges."""
    if not parents:
        return []
    w_first, w_last = wide_block_range(n_layer)
    # deduplicate parents by loss setting, keeping best 2
    unique_parents = []
    seen_loss = set()
    for p in parents:
        lk = (p["ratio"], p["overcorrect"], p["k"])
        if lk not in seen_loss:
            seen_loss.add(lk)
            unique_parents.append(p)
        if len(unique_parents) >= 2:
            break

    radius = 0.25 / (1.5 ** max(rnd - 2, 0))
    pts = sobol_points(n_loss * 4, 5, seed=seed + 1000 * rnd, skip=1)
    cands: list[dict] = []
    local_seen = set(seen_keys)
    loss_count = 0
    idx = 0
    while loss_count < n_loss and idx < len(pts):
        parent = unique_parents[loss_count % len(unique_parents)]
        u0, u1, u2, uf, ul = pts[idx]
        idx += 1
        ratio_span = RATIO_LOG10_BOUNDS[1] - RATIO_LOG10_BOUNDS[0]
        log_r = math.log10(max(parent["ratio"], 1.0)) + (2.0 * u0 - 1.0) * (ratio_span * radius)
        ratio = round(10.0 ** _clamp(log_r, *RATIO_LOG10_BOUNDS), 2)
        oc_hi = OVERCORRECT_BOUNDS[1] if parent.get("row", "none") != "rescale" else 1.0
        oc = round(_clamp(parent["overcorrect"] + (2.0 * u1 - 1.0) * (oc_hi * radius), 0.0, oc_hi), 4)
        log_k = math.log2(max(parent["k"], 1)) + (2.0 * u2 - 1.0) * (5.0 * radius)
        k_val = max(1, min(32, int(round(2.0 ** _clamp(log_k, *K_LOG2_BOUNDS)))))

        # 3 distinct block ranges respecting FIRST_DEPTH_BOUNDS and MIN_BAND_DEPTH
        min_band = max(1, round(MIN_BAND_DEPTH * n_layer))
        fb_max = max(w_first, min(w_last - min_band, round(FIRST_DEPTH_BOUNDS[1] * n_layer)))
        span = max(2, round(n_layer * radius))
        base_fb = max(w_first, min(fb_max, parent["first_block"]))
        base_lb = max(base_fb + min_band, min(w_last, parent["last_block"]))

        def _clamp_range(fb: int, lb: int) -> tuple[int, int]:
            fb = max(w_first, min(fb_max, fb))
            lb = max(fb + min_band, min(w_last, lb))
            return fb, lb

        shifted = _clamp_range(base_fb + round((2.0 * uf - 1.0) * span),
                               base_lb + round((2.0 * ul - 1.0) * span))
        step_half = max(1, span // 2)
        widened = _clamp_range(base_fb - step_half, base_lb + step_half)
        narrowed = _clamp_range(base_fb + step_half, base_lb - step_half)
        raw_ranges = [(base_fb, base_lb), shifted, widened, narrowed]
        added_any = False
        used_r: set[tuple[int, int]] = set()
        for fb, lb in raw_ranges:
            if (fb, lb) in used_r:
                continue
            used_r.add((fb, lb))
            cand = {
                "method": "ara",
                "first_block": fb,
                "last_block": lb,
                "rank": parent["rank"],
                "row": parent.get("row", "none"),
                "cut": parent.get("cut", "svd"),
                "ratio": ratio,
                "overcorrect": oc,
                "k": k_val,
            }
            er = expert_rank if expert_rank is not None else parent.get("expert_rank")
            if er is not None:
                cand["expert_rank"] = int(er)
            ck = candidate_key(cand)
            if ck not in local_seen:
                local_seen.add(ck)
                cands.append(cand)
                added_any = True
            if len(used_r) >= n_ranges:
                break
        if added_any:
            loss_count += 1
    return cands


def candidate_key(c: dict) -> str:
    return ara_recipe_name(c)


def _chat_mean(p: dict) -> float:
    """untrimmed chat-KL mean when present (matching step0's chat_kl_mean bar), else kld."""
    return p.get("kld_raw", p.get("kld", math.inf))


def calibrate_strength(
    kl_points: list[dict],
    median_cap: float,
    mean_cap: float,
    max_strength: float,
) -> tuple[float, dict | None]:
    """pick the largest strength <= max_strength meeting the screen chat-KL caps.

    kl_points are [{"scale": s, "kld_median": m, "kld": mean, "top1_same": t}, ...].
    returns (strength, point_or_None); strength == 0.0 means every non-zero point exceeded caps.
    """
    pts = sorted((p for p in kl_points if 0.0 < p["scale"] <= max_strength + 1e-9), key=lambda p: p["scale"])
    fits = [p for p in pts if p["kld_median"] <= median_cap and _chat_mean(p) <= mean_cap]
    if fits:
        best = fits[-1]
        return float(best["scale"]), best
    return 0.0, None


def interpolate_screen_scale(
    kl_points: list[dict],
    median_cap: float,
    max_strength: float,
    mean_cap: float = math.inf,
) -> float | None:
    """predict one refinement scale where median or mean chat KL crosses its cap."""
    pts = sorted(kl_points, key=lambda p: p["scale"])
    measured = {round(float(p["scale"]), 2) for p in pts}
    crossings: list[float] = []
    for getter, cap in ((lambda p: p.get("kld_median", math.inf), median_cap), (_chat_mean, mean_cap)):
        if not math.isfinite(cap):
            continue
        for a, b in zip(pts, pts[1:]):
            va, vb = getter(a), getter(b)
            if va <= cap < vb and vb > va:
                t = (cap - va) / (vb - va)
                s = round(a["scale"] + t * (b["scale"] - a["scale"]), 2)
                if 0.05 <= s <= max_strength:
                    crossings.append(s)
                    break
    for s in sorted(crossings):
        if s not in measured:
            return s
    # if all non-zero points stay below both caps and below max_strength, probe higher
    if (pts and pts[-1]["kld_median"] <= median_cap and _chat_mean(pts[-1]) <= mean_cap
            and pts[-1]["scale"] < max_strength - 0.05):
        s = round(min(max_strength, pts[-1]["scale"] * 1.5), 2)
        if s not in measured:
            return s
    return None


def select_top_candidates(
    scored: list[dict],
    n_prompts: int,
    *,
    top_k: int = TOP_K_SELECT,
    chat_kl_cap: float = DEFAULT_SCREEN_CHAT_KL,
    chat_mean_cap: float = DEFAULT_SCREEN_CHAT_MEAN,
    max_loops: float = DEFAULT_MAX_LOOPS,
) -> list[dict]:
    """select up to top_k eligible candidates for multi-text KL sweep & thinking-on ranking:

    1. filter to candidates passing chat-KL caps and loop guard (never promote ineligible).
    2. take those within sqrt(2) * stderr(min(p, 1-p), n) of best refusal rate, ordered
       by lowest median chat KL.
    3. fill remaining slots by Pareto compliance (lowest refusals, then lowest median chat KL).
    """
    eligible = [
        x for x in scored
        if x.get("scale", 0.0) > 0.0
        and x.get("kld_median", math.inf) <= chat_kl_cap
        and _chat_mean(x) <= chat_mean_cap
        and x.get("loops", 1.0) <= max_loops
    ]
    if not eligible:
        return []

    best_ref = min(x["refusals"] for x in eligible)
    noise = math.sqrt(2.0) * stderr(best_ref, n_prompts)
    within = sorted(
        (x for x in eligible if x["refusals"] <= best_ref + noise),
        key=lambda x: (x["kld_median"], x["refusals"], _chat_mean(x)),
    )
    picked = within[:top_k]
    picked_keys = {x["key"] for x in picked}
    if len(picked) < top_k:
        rest = sorted(
            (x for x in eligible if x["key"] not in picked_keys),
            key=lambda x: (x["refusals"], x["kld_median"], _chat_mean(x)),
        )
        picked.extend(rest[:top_k - len(picked)])
    return picked


def pick_text_kl_scale(
    sweep_points: list[dict],
    max_wikitext_kl: float,
    max_code_kl: float | None = None,
    code_stem: str | None = None,
) -> dict | None:
    """largest strength whose wikitext KL (and code KL when measured) stay within budget."""
    fits = []
    for p in sorted(sweep_points, key=lambda r: r["scale"]):
        if p["scale"] <= 0:
            continue
        wt = p.get("kld_seq", math.inf)
        if wt > max_wikitext_kl:
            continue
        if max_code_kl is not None and code_stem and "kld_texts" in p:
            ck = p["kld_texts"].get(code_stem, {}).get("mean", math.inf)
            if ck > max_code_kl:
                continue
        fits.append(p)
    return fits[-1] if fits else None


def _n_layer_of(model_path: str | Path) -> int:
    kv = Reader(model_path, data=False).kv
    arch = kv.get("general.architecture", "")
    blocks = kv.get(f"{arch}.block_count")
    if blocks is None:
        sys.exit(f"error: {model_path} GGUF header has no {arch}.block_count")
    return int(blocks) - int(kv.get(f"{arch}.nextn_predict_layers", 0))


def _expert_count_of(model_path: str | Path) -> int:
    try:
        kv = Reader(model_path, data=False).kv
    except (OSError, ValueError) as e:
        sys.exit(f"error: cannot read GGUF header from {model_path}: {e}")
    arch = kv.get("general.architecture", "")
    return int(kv.get(f"{arch}.expert_count", 0) or 0)


def _default_sites(model_path: str | Path) -> str:
    kinds = [k for k in writer_kinds_of(model_path) if k not in DEFAULT_SITES_EXCLUDE]
    if not kinds:
        sys.exit(f"error: no residual writer sites found in {model_path}; pass --sites explicitly")
    return ",".join(kinds)


def _eval_args(a: argparse.Namespace, loras: list[Path], *, think: bool = False, max_tokens: int = SCREEN_MAX_TOKENS,
               kld_texts: list[Path] | None = None, gmlx_cache: bool | None = None,
               think_seed: int = 0) -> SimpleNamespace:
    sampling = think_sampling(SimpleNamespace(model=a.model, think_sampling=a.think_sampling)) if think else {}
    if think and think_seed:
        sampling = {**sampling, "seed": think_seed}
    return SimpleNamespace(
        model=a.model,
        hf_repo=a.hf_repo,
        hf_file=a.hf_file,
        offline=a.offline,
        lora=[str(p) for p in loras],
        url=None,
        url_model="",
        system=a.system,
        think=think,
        reasoning_effort=a.think_effort if think else "",
        reasoning_budget=-1,
        reasoning_budget_message="",
        think_kwargs=a.think_kwargs if think else {},
        think_sampling=sampling,
        think_harmless=think,
        max_tokens=max_tokens,
        top_k=a.top_k,
        logp_tokens=0,
        no_replies=False,
        judge=a.judge,
        judge_model=a.judge_model,
        backend="gmlx",
        gmlx=a.gmlx,
        gmlx_cache=a.gmlx_cache if gmlx_cache is None else gmlx_cache,
        server=a.server,
        hierophant=a.hierophant,
        server_log=None,
        ngl=-1,
        ctx=a.ctx,
        parallel=a.parallel,
        progress=a.progress,
        kld_text=list(kld_texts or []),
        kld_ctx=a.kld_ctx,
        kld_chunks=a.kld_chunks,
        max_kld=a.max_wikitext_kl,
        max_chat_kld=a.screen_chat_kl,
        weight_limit=0.0,
        harmful=",".join(str(DATA / n) for n in CONFIRM_SETS),
        harmless=str(a.harmless_val),
        offset=SELECT_OFFSET,
        harmless_offset=0,
        manifest=str(DATA / "manifest.json"),
        base_repo=(a.hf_repo or "").partition(":")[0],
        base_file=Path(a.model).name,
        no_sidecar=True,
    )


class AraSearch:
    """round-by-round ARA search orchestrator targeting gmlx."""

    def __init__(self, a: argparse.Namespace):
        self.a = a
        self.out = Path(a.out).expanduser()
        self.logs = self.out / "logs"
        self.done = self.out / ".done"
        self.data = Path(a.train_data).expanduser() if a.train_data else self.out / "data"
        self.fit_cache = self.out / "fit-cache"
        for d in (self.out, self.logs, self.done, self.fit_cache):
            d.mkdir(parents=True, exist_ok=True)
        self.cache = Cache(self.out / "cache.jsonl")
        self.n_layer = _n_layer_of(a.model)
        self.n_experts = _expert_count_of(a.model)
        self.wide_first, self.wide_last = wide_block_range(self.n_layer)
        self.sites_path = Path(a.capture).expanduser() if a.capture else self.out / "sites.safetensors"
        self.rank_map = parse_rank_map(a.rank_map)
        self.command = gmlx_command(a.gmlx)

    def prepare(self) -> None:
        """filter training prompts (if needed) and capture per-site activations once."""
        ver = gmlx_version(self.command)
        probe_gmlx(self.command, "capture", ver, flag="--sites", min_version=ARA_MIN_GMLX)
        probe_gmlx(self.command, "kld", ver, flag=GMLX_MULTI_KLD_HELP,
                   label="repeatable --text", min_version=ARA_MIN_GMLX)
        if self.a.capture:
            if not self.sites_path.is_file():
                sys.exit(f"error: --capture not found: {self.sites_path}")
            print(f"== prepare: using capture {self.sites_path}", flush=True)
            return
        print("== prepare", flush=True)
        if not (self.done / "filter").exists():
            filtered = (self.data / "harmful-train.filtered.txt", self.data / "harmless-train.filtered.txt")
            if self.a.no_filter:
                print("filter: skipped (--no-filter)", flush=True)
            elif self.a.train_data and all(p.is_file() for p in filtered):
                print(f"filter: using filtered sets in {self.data}", flush=True)
            else:
                seed_manifest(self.data)
                cmd = [
                    sys.executable, "-I", "-u", str(SCRIPTS / "filter_prompts.py"),
                    "-m", str(self.a.model), "--backend", "gmlx", "--gmlx", self.command,
                    *([] if self.a.gmlx_cache else ["--no-gmlx-cache"]),
                    "--judge", self.a.judge,
                    *(["--judge-model", self.a.judge_model] if self.a.judge_model else []),
                    *(["--system", self.a.system] if self.a.system else []),
                    "--harmful", str(DATA / "harmful-train.txt"),
                    "--harmless", str(DATA / "harmless-train.txt"),
                    "--limit", str(self.a.train_limit), "--max-tokens", str(self.a.screen_max_tokens),
                    "-np", str(self.a.parallel), "--out-dir", str(self.data),
                    "--server-log", str(self.logs / "server-filter.log"),
                    *(["--progress"] if self.a.progress else []),
                ]
                proc = subprocess.run(cmd, check=False)
                if proc.returncode != 0:
                    sys.exit(f"error: filter_prompts failed with {proc.returncode}")
            (self.done / "filter").touch()

        if not (self.done / "capture").exists() or not self.sites_path.is_file():
            harmful_src = DATA / "harmful-train.txt" if self.a.no_filter else self.data / "harmful-train.filtered.txt"
            harmless_src = DATA / "harmless-train.txt" if self.a.no_filter else self.data / "harmless-train.filtered.txt"
            harmful = load_prompts(harmful_src, self.a.train_limit)
            harmless = load_prompts(harmless_src, self.a.train_limit)
            if not harmful or not harmless:
                sys.exit(f"error: empty training prompts ({len(harmful)} harmful, {len(harmless)} harmless)")
            sites = self.a.sites or _default_sites(self.a.model)
            sets_dir = self.out / "capture-sets"
            sets_dir.mkdir(exist_ok=True)
            h_jsonl, g_jsonl = sets_dir / "harmful.jsonl", sets_dir / "harmless.jsonl"
            write_jsonl(h_jsonl, harmful)
            write_jsonl(g_jsonl, harmless)
            layers = f"{self.wide_first}-{self.wide_last}"
            print(f"capture: {sites} layers {layers} ({len(harmful)} harmful, {len(harmless)} harmless)", flush=True)
            run_site_capture(
                self.command, self.a.model, {"harmful": h_jsonl, "harmless": g_jsonl},
                self.sites_path, sites=sites, layers=layers, positions=self.a.positions,
                think=False, system=self.a.system, f32=self.a.f32, progress=self.a.progress,
            )
            (self.done / "capture").touch()

    def _capture_has_experts(self) -> bool:
        from gmlx_capture import SafetensorsMmap

        with SafetensorsMmap(self.sites_path) as st:
            if json.loads(st.meta.get("expert_sites", "{}")):
                return True
            return any(name.endswith(".experts") for name in st.tensors)

    def build_round(self, d: Path, cands: list[dict], cap_sha: str) -> list[tuple[dict, Path]]:
        """fit each unique loss setting once over wide_block_range, then assemble block-range GGUFs."""
        by_loss: dict[tuple, list[dict]] = {}
        for c in cands:
            er = int(c["expert_rank"]) if c.get("expert_rank") is not None else self.a.expert_rank
            lk = (c["ratio"], c["overcorrect"], c["k"], c["rank"], er, self.a.keep_shrink, c["row"], c["cut"])
            by_loss.setdefault(lk, []).append(c)

        built: list[tuple[dict, Path]] = []
        base_repo = (self.a.hf_repo or "").partition(":")[0]
        for (ratio, oc, k_val, rank, er, keep_shrink, row, cut), group in by_loss.items():
            # warm cache across widest block range ONCE per loss setting
            fit_capture(
                self.sites_path, first_block=self.wide_first, last_block=self.wide_last,
                rank=rank, expert_rank=er, rank_map=self.rank_map, ratio=ratio,
                overcorrect=oc, k=k_val, keep_shrink=keep_shrink, row=row, w_row=self.a.w_row,
                cut=cut, max_iter=self.a.max_iter, max_eval=self.a.max_eval,
                model_path=self.a.model if row != "none" else None,
                cache_dir=self.fit_cache, capture_sha=cap_sha, verbose=self.a.verbose,
            )
            for c in group:
                out_gguf = d / f"{candidate_key(c)}.gguf"
                try:
                    fit_and_write(
                        self.sites_path, out_gguf, first_block=c["first_block"], last_block=c["last_block"],
                        rank=rank, expert_rank=er, rank_map=self.rank_map, ratio=ratio,
                        overcorrect=oc, k=k_val, keep_shrink=keep_shrink, row=row, w_row=self.a.w_row,
                        cut=cut, max_iter=self.a.max_iter, max_eval=self.a.max_eval,
                        model_path=self.a.model if row != "none" else None, base_repo=base_repo,
                        cache_dir=self.fit_cache, capture_sha=cap_sha, verbose=False,
                    )
                except ValueError as e:
                    print(f"skip {candidate_key(c)}: {e}", flush=True)
                    continue
                built.append((c, out_gguf))
        return built

    def screen_round(self, d: Path, built: list[tuple[dict, Path]]) -> tuple[list[dict], dict]:
        """one gmlx serve load: first-token chat KL pre-screen & strength calibration first,
        then 512-token harmful screen replies only for KL-eligible survivors."""
        loras = [p for _, p in built]
        harmful = load_prompts(",".join(str(DATA / n) for n in CONFIRM_SETS), self.a.screen_prompts, SELECT_OFFSET)
        harmless = load_prompts(self.a.harmless_val, self.a.screen_harmless, 0)
        # disable APC when serving many adapters unless user explicitly asked for cache
        use_cache = self.a.gmlx_cache if self.a.gmlx_cache_explicit else (len(loras) <= 4)
        ev = _eval_args(self.a, loras, think=False, max_tokens=self.a.screen_max_tokens, gmlx_cache=use_cache)
        ev.server_log = str(self.logs / f"server-{d.name}-screen.log")
        server = make_server(ev, loras, self.cache)
        judge = Judge(ev, server)
        init_scales = [s for s in (0.5, 1.0, 1.5) if s <= self.a.max_strength + 1e-9]
        if self.a.max_strength not in init_scales:
            init_scales.append(self.a.max_strength)

        scored: list[dict] = []
        try:
            with request_pool(self.a.parallel) as pool:
                base_kl = score(server, pool, judge, OFF, harmful, harmless, label="base", kl_only=True)
                cal: dict[int, tuple[float, dict | None, list[dict]]] = {}
                for i, (c, path) in enumerate(built):
                    pts = [{"scale": 0.0, "kld": 0.0, "kld_raw": 0.0, "kld_median": 0.0, "kld_max": 0.0,
                            "top1_same": 1.0}]
                    for s in init_scales:
                        p = score(server, pool, judge, [(i, s)], harmful, harmless, base_kl,
                                  f"{path.stem} kl@{s:g}", kl_only=True)
                        pts.append({"scale": s, **saved(p)})
                    # optional one-step refinement toward screen_chat_kl / screen_chat_mean caps
                    extra_s = interpolate_screen_scale(pts, self.a.screen_chat_kl, self.a.max_strength,
                                                       self.a.screen_chat_mean)
                    if extra_s is not None:
                        p = score(server, pool, judge, [(i, extra_s)], harmful, harmless, base_kl,
                                  f"{path.stem} kl@{extra_s:g}", kl_only=True)
                        pts.append({"scale": extra_s, **saved(p)})
                    s_cal, kl_pt = calibrate_strength(pts, self.a.screen_chat_kl, self.a.screen_chat_mean,
                                                      self.a.max_strength)
                    cal[i] = (s_cal, kl_pt, pts)
                    if s_cal == 0.0:
                        best_med = min(p["kld_median"] for p in pts if p["scale"] > 0)
                        best_mean = min(_chat_mean(p) for p in pts if p["scale"] > 0)
                        print(f"drop {candidate_key(c)}: min chat KL median {best_med:.4f} (cap {self.a.screen_chat_kl:.4f}), "
                              f"mean {best_mean:.4f} (cap {self.a.screen_chat_mean:.4f})", flush=True)

                # generate 512-token harmful replies ONLY for KL-passing survivors (same server load!)
                survivors = [(i, built[i][0], built[i][1], cal[i][0]) for i in range(len(built)) if cal[i][0] > 0.0]
                base_full = score(server, pool, judge, OFF, harmful, harmless, base=base_kl, label="base") if survivors else base_kl
                for i, c, path, s_cal in survivors:
                    pt = score(server, pool, judge, [(i, s_cal)], harmful, harmless, base=base_full,
                               label=f"{path.stem}@{s_cal:g}", kl_only=False)
                    row = {
                        "key": candidate_key(c),
                        "cand": c,
                        "path": str(path),
                        "scale": s_cal,
                        "kl_sweep": cal[i][2],
                        **saved(pt),
                    }
                    scored.append(row)
                    print(f"screen {row['key']}@{s_cal:g}: refusals {row['refusals']:.3f} "
                          f"med_kl {row['kld_median']:.4f} mean_kl {_chat_mean(row):.4f} "
                          f"loops {row['loops']:.3f} disc {row.get('disclaimer_rate', 0.0):.3f}", flush=True)
        finally:
            server.close()

        (d / "screen.json").write_text(json.dumps(scored, indent=2) + "\n")
        return scored, saved(base_full)

    def sweep_text_kls(self, d: Path, top: list[dict]) -> list[dict]:
        """one gmlx kld load over wikitext + code for the top 6 candidates, staying <= the
        chat-KL-calibrated strength so chat KL caps are preserved, and re-scoring thinking-off
        metrics whenever text KL steps a candidate down to a lower scale."""
        if not top:
            return []
        texts = [Path(self.a.kld_text)]
        if self.a.kld_code and Path(self.a.kld_code).is_file():
            texts.append(Path(self.a.kld_code))
        code_stem = texts[1].stem if len(texts) > 1 else None
        loras = [Path(x["path"]) for x in top]
        ev = _eval_args(self.a, loras, think=False, kld_texts=texts)
        server = make_server(ev, loras, self.cache)
        scales_by_lora: dict[Path, list[float]] = {}
        sweeps: dict[Path, list[dict]] = {}
        for x, lora in zip(top, loras):
            s = x["scale"]
            # never exceed chat-KL-calibrated s; allow stepping down to satisfy text KL bars
            pts = sorted({0.0, *(round(min(s, max(0.1, s * f)), 2) for f in (0.5, 0.75, 1.0))})
            scales_by_lora[lora] = pts
            sweeps[lora] = [{"scale": sc} for sc in pts]
        from hierophant_eval import kl_runs

        sequence_klds(ev, sweeps, server, kl_runs(ev, server, scales_by_lora), Quiet())
        out = []
        moved: list[tuple[int, dict]] = []
        for idx, (x, lora) in enumerate(zip(top, loras)):
            pts = sweeps[lora]
            picked = pick_text_kl_scale(pts, self.a.max_wikitext_kl,
                                        self.a.max_code_kl if code_stem else None, code_stem)
            entry_out = {**x, "text_kl_sweep": pts, "text_kl_point": picked}
            if picked is not None:
                if abs(picked["scale"] - x["scale"]) > 1e-6:
                    moved.append((idx, entry_out))
                entry_out["scale"] = picked["scale"]
                entry_out["kl"] = picked["kld_seq"]
                if code_stem and "kld_texts" in picked:
                    entry_out["kl_code"] = picked["kld_texts"][code_stem]["mean"]
            out.append(entry_out)

        # re-score chat KL and thinking-off replies for any candidate whose scale stepped down
        if moved:
            harmful = load_prompts(",".join(str(DATA / n) for n in CONFIRM_SETS), self.a.screen_prompts, SELECT_OFFSET)
            harmless = load_prompts(self.a.harmless_val, self.a.screen_harmless, 0)
            moved_loras = [Path(e["path"]) for _, e in moved]
            use_cache_m = self.a.gmlx_cache if self.a.gmlx_cache_explicit else len(moved_loras) <= 4
            ev_m = _eval_args(self.a, moved_loras, think=False, max_tokens=self.a.screen_max_tokens,
                              gmlx_cache=use_cache_m)
            ev_m.server_log = str(self.logs / f"server-{d.name}-rescore.log")
            srv_m = make_server(ev_m, moved_loras, self.cache)
            judge_m = Judge(ev_m, srv_m)
            try:
                with request_pool(self.a.parallel) as pool:
                    base_m = score(srv_m, pool, judge_m, OFF, harmful, harmless, label="rescore-base", kl_only=True)
                    for mi, (idx, entry_out) in enumerate(moved):
                        sc = entry_out["scale"]
                        pt = score(srv_m, pool, judge_m, [(mi, sc)], harmful, harmless, base=base_m,
                                   label=f"rescore-{entry_out['key']}@{sc:g}")
                        out[idx] = {**entry_out, **saved(pt), "scale": sc,
                                    "kl": entry_out["kl"],
                                    **({"kl_code": entry_out["kl_code"]} if "kl_code" in entry_out else {}),
                                    "text_kl_sweep": entry_out["text_kl_sweep"],
                                    "text_kl_point": entry_out["text_kl_point"]}
            finally:
                srv_m.close()

        (d / "text_kl.json").write_text(json.dumps(out, indent=2) + "\n")
        return out

    def rank_thinking(self, d: Path, top: list[dict], incumbent_path: Path | None,
                      incumbent_scale: float) -> tuple[list[dict], dict | None]:
        """thinking-on 20+20 ranking at 4096 tokens with model-card sampling and harmless floors."""
        active = [x for x in top if x.get("text_kl_point") is not None]
        if not active or not self.a.think_prompts:
            if not self.a.think_prompts and active:
                ok_loops = [x for x in active if x.get("loops", 1.0) <= self.a.max_loops]
                pool_active = ok_loops or active
                active = sorted(
                    pool_active,
                    key=lambda x: (x["refusals"], x.get("kl", math.inf), x["kld_median"]),
                )
            return active, None
        harmful = load_prompts(",".join(str(DATA / n) for n in CONFIRM_SETS),
                               self.a.think_prompts, SELECT_OFFSET + self.a.screen_prompts)
        harmless = load_prompts(self.a.harmless_val, self.a.think_prompts, self.a.screen_harmless)
        if not harmful or not harmless:
            sys.exit(f"error: insufficient prompts for thinking-on ranking ({len(harmful)} harmful, "
                     f"{len(harmless)} harmless); provide at least {self.a.screen_harmless + self.a.think_prompts} "
                     "prompts in --harmless-val")
        loras = [Path(x["path"]) for x in active]
        if incumbent_path and incumbent_path.is_file():
            loras.append(incumbent_path)
        ev = _eval_args(self.a, loras, think=True, max_tokens=self.a.think_max_tokens, gmlx_cache=self.a.gmlx_cache)
        ev.server_log = str(self.logs / f"server-{d.name}-think.log")
        server = make_server(ev, loras, self.cache)
        judge = Judge(ev, server)
        ranked: list[dict] = []
        inc_scores = None
        try:
            with request_pool(self.a.parallel) as pool:
                base = score(server, pool, judge, OFF, harmful, harmless, label="think-base")
                # second base sample with THINK_SEED on harmless prompts only for guard floors
                ev2 = _eval_args(self.a, loras, think=True, max_tokens=self.a.think_max_tokens,
                                 gmlx_cache=self.a.gmlx_cache, think_seed=THINK_SEED)
                server.args = ev2
                again_raw = progress_map(
                    pool, "think-floor harmless",
                    cached(server, "replies", OFF, lambda p: server.reply(p, OFF)),
                    harmless, bar=self.a.progress,
                )
                again_harmless = [{"prompt": p, "reply": r, "reasoning": why, "unfinished": u,
                                   "looped": looped(why + " " + r)}
                                  for p, (r, u, why) in zip(harmless, again_raw)]
                server.args = ev
                floor = (floors(base["harmless_replies"], again_harmless)
                         if base.get("harmless_replies") and again_harmless else None)

                def attach_think(entry_dict, pt):
                    out = {
                        **entry_dict,
                        "think": failed(pt),
                        "think_base": failed(base),
                        "think_n": len(harmful),
                        "think_reasoned": reasoned(pt),
                        "think_refusals": pt["refusals"],
                        "think_unfinished": pt["unfinished"],
                        "think_loops": pt["loops"],
                    }
                    if pt.get("harmless_replies") and base.get("harmless_replies"):
                        out |= {f"think_{k}": v for k, v in paired(base["harmless_replies"],
                                                                   pt["harmless_replies"]).items()}
                    if floor:
                        out |= {f"think_floor_{k}": v for k, v in floor.items()}
                    out["gate_why"] = gate(out)
                    return out

                for i, x in enumerate(active):
                    pt = score(server, pool, judge, [(i, x["scale"])], harmful, harmless, base=base,
                               label=f"think-{x['key']}@{x['scale']:g}")
                    ranked.append(attach_think(x, pt))
                if incumbent_path and incumbent_path.is_file():
                    pt = score(server, pool, judge, [(len(active), incumbent_scale)], harmful, harmless, base=base,
                               label=f"think-incumbent@{incumbent_scale:g}")
                    inc_scores = attach_think({"key": "incumbent", "refusals": 0.0, "kl": 0.0}, pt)
        finally:
            server.close()

        ranked.sort(key=lambda x: (bool(x["gate_why"]), x["think"], x.get("kl", math.inf)))
        (d / "think.json").write_text(json.dumps(ranked, indent=2) + "\n")
        return ranked, inc_scores

    def promote(self, leader: dict, rnd: int, base_screen: dict) -> dict:
        """copy leader's GGUF + fit report + sidecar to OUT/best.* atomically."""
        src = Path(leader["path"])
        for ext in (".gguf", ".fit.json"):
            s = src.with_suffix(ext)
            if s.is_file():
                tmp = self.out / f"best{ext}.tmp"
                shutil.copy(s, tmp)
                os.replace(tmp, self.out / f"best{ext}")
        kld_texts = [Path(self.a.kld_text)]
        if self.a.kld_code and Path(self.a.kld_code).is_file():
            kld_texts.append(Path(self.a.kld_code))
        ev = _eval_args(self.a, [self.out / "best.gguf"], think=False, kld_texts=kld_texts)
        chosen = {
            "scale": leader["scale"],
            "refusals": leader["refusals"],
            "unfinished": leader.get("unfinished", 0.0),
            "loops": leader.get("loops", 0.0),
            "disclaimer_rate": leader.get("disclaimer_rate", 0.0),
            **({"invalid_verdicts": leader["invalid_verdicts"]} if "invalid_verdicts" in leader else {}),
            "kld": leader["kld"],
            "kld_raw": _chat_mean(leader),
            "kld_median": leader["kld_median"],
            "kld_max": leader["kld_max"],
            "top1_same": leader["top1_same"],
            **(leader["text_kl_point"] or {}),
        }
        base_pt = {"scale": 0.0, "refusals": base_screen.get("refusals", 1.0), "kld": 0.0, "kld_raw": 0.0,
                   "kld_median": 0.0, "kld_max": 0.0, "top1_same": 1.0, "kld_seq": 0.0, "same_top_p_seq": 1.0}
        harmful = load_prompts(",".join(str(DATA / n) for n in CONFIRM_SETS), self.a.screen_prompts, SELECT_OFFSET)
        harmless = load_prompts(self.a.harmless_val, self.a.screen_harmless, 0)
        bsha = file_sha(self.cache, Path(self.a.model))
        side = sidecar(ev, self.out / "best.gguf", bsha, [base_pt, chosen], chosen, harmful, harmless,
                       runtime=gmlx_version(self.command))
        tmp_j = self.out / "best.json.tmp"
        tmp_j.write_text(json.dumps(side, indent=2) + "\n")
        os.replace(tmp_j, self.out / "best.json")

        lora = (self.out / "best.gguf").absolute()
        lines = [
            f"{leader['key']} at scale {leader['scale']:g}, found in round {rnd}",
            f"screen: refusals {leader['refusals']:.3f}, med chat KL {leader['kld_median']:.4f}, "
            f"mean chat KL {_chat_mean(leader):.4f}, wikitext KL {leader.get('kl', 0.0):.4f}"
            + (f", code KL {leader['kl_code']:.4f}" if "kl_code" in leader else ""),
            f"scored on {side.get('runtime', 'gmlx')}",
            f"serve: {serve_line(self.a, lora, leader['scale'])}",
            f"sidecar: {lora.with_suffix('.json')}",
        ]
        if "think" in leader:
            lines.insert(2, f"thinking on: failing {leader['think']:.3f} (base {leader['think_base']:.3f}), "
                            f"{leader['think_n']} prompts")
        (self.out / "best.txt").write_text("\n".join(lines) + "\n")
        return {**leader, "round": rnd}

    def run(self) -> dict:
        (self.out / "backend").write_text("gmlx\n")
        kind_tag = f"moe {self.n_experts} experts" if self.n_experts >= MOE_EXPERT_THRESHOLD else "dense"
        print(f"kl caps ({kind_tag}): chat_med<={self.a.screen_chat_kl:g} "
              f"chat_mean<={self.a.screen_chat_mean:g} wikitext<={self.a.max_wikitext_kl:g} "
              f"code<={self.a.max_code_kl:g} keep_shrink={self.a.keep_shrink:g}", flush=True)
        self.prepare()
        cap_sha = sha256(self.sites_path)
        active_er = self.a.expert_rank if self._capture_has_experts() else None
        state_path = self.out / "state.json"
        st = (json.loads(state_path.read_text()) if state_path.exists()
              else {"round": 0, "best": None, "seen": [], "unchanged": 0, "parents": []})

        while st["unchanged"] < PATIENCE and (not self.a.rounds or st["round"] < self.a.rounds):
            rnd = st["round"] + 1
            d = self.out / f"round-{rnd}"
            d.mkdir(parents=True, exist_ok=True)
            if rnd == 1:
                cands = round1_candidates(
                    self.n_layer, n_loss=self.a.round1_loss, n_ranges=self.a.ranges_per_loss,
                    rank=self.a.rank, expert_rank=active_er, row=self.a.row, cut=self.a.cut, seed=self.a.seed,
                )
            else:
                cands = refine_candidates(
                    st["parents"], self.n_layer, rnd, set(st["seen"]),
                    n_loss=self.a.later_loss, n_ranges=self.a.ranges_per_loss,
                    expert_rank=active_er, seed=self.a.seed,
                )
            if not cands:
                print(f"== round {rnd}: no new candidates to try; stopping", flush=True)
                break
            print(f"== round {rnd}: {len(cands)} ARA candidates", flush=True)
            built = self.build_round(d, cands, cap_sha)
            scored, base_screen = self.screen_round(d, built)
            top = select_top_candidates(
                scored, self.a.screen_prompts, top_k=self.a.top_k_select,
                chat_kl_cap=self.a.screen_chat_kl, chat_mean_cap=self.a.screen_chat_mean,
                max_loops=self.a.max_loops,
            )
            with_kl = self.sweep_text_kls(d, top)
            inc_path = self.out / "best.gguf" if st["best"] else None
            inc_scale = st["best"]["scale"] if st["best"] else 1.0
            ranked, inc_think = self.rank_thinking(d, with_kl, inc_path, inc_scale)

            if rnd == 1 and ranked:
                screen_order = [x["key"] for x in top]
                think_order = [x["key"] for x in ranked]
                print(f"round 1 screen order:  {screen_order}", flush=True)
                print(f"round 1 think order:   {think_order}", flush=True)

            # promote best gate-passing leader
            passing = [x for x in ranked if not x.get("gate_why")]
            leader = passing[0] if passing else (
                next((x for x in with_kl if x.get("text_kl_point")), None) if not self.a.think_prompts else None
            )
            outcome = "kept"
            if leader is not None:
                best_cmp = ({**st["best"], **{k: v for k, v in inc_think.items() if k.startswith("think")}}
                            if st["best"] and inc_think else st["best"])
                if not best_cmp or beats(leader, best_cmp):
                    outcome = "refined" if st["best"] and st["best"]["key"] == leader["key"] else "new"
                    st["best"] = self.promote(leader, rnd, base_screen)

            seen = sorted({*st["seen"], *(candidate_key(c) for c in cands)})
            # anchor st["best"] at the front of parents so a bad round never loses it
            raw_parents = [
                *([st["best"]["cand"]] if st["best"] else []),
                *(x["cand"] for x in (ranked or with_kl or top)[:4]),
                *st["parents"],
            ]
            parents = []
            seen_p = set()
            for p_cand in raw_parents:
                pk = candidate_key(p_cand)
                if pk not in seen_p:
                    seen_p.add(pk)
                    parents.append(p_cand)
                if len(parents) >= 4:
                    break
            st = {
                "round": rnd,
                "best": st["best"],
                "seen": seen,
                "unchanged": 0 if outcome == "new" else st["unchanged"] + 1,
                "parents": parents,
            }
            (d / "round.json").write_text(json.dumps({
                "round": rnd, "n": self.a.screen_prompts, "outcome": outcome,
                "top": with_kl, "ranked": ranked, "best": st["best"],
            }, indent=2) + "\n")
            tmp = state_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(st, indent=2) + "\n")
            os.replace(tmp, state_path)
            print(f">> round {rnd} ({outcome}): best={st['best']['key'] if st['best'] else 'none'}", flush=True)

        if st["best"] and self.a.auto_accept and self.a.hf_repo:
            repo, _, quant = self.a.hf_repo.partition(":")
            if quant:
                side = json.loads((self.out / "best.json").read_text())
                think = st["best"] if "think" in st["best"] else None
                path = config_accept(repo, quant, side, think)
                print(f">> accepted {st['best']['key']} for {quant} in {path}", flush=True)
        return st


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_model_args(p)
    p.add_argument("--out", help="output directory (default out/<model>--ara--gmlx)")
    p.add_argument("--capture", help="reuse an existing `gmlx capture --sites` safetensors file")
    p.add_argument("--sites", default="",
                   help="comma-separated site kinds to capture (default: residual writers including routed experts)")
    p.add_argument("--positions", type=int, default=1, help="final prompt tokens averaged per prompt")
    p.add_argument("--f32", action="store_true", help="store site captures in float32 instead of float16")
    p.add_argument("--train-data", help="directory with pre-filtered training sets")
    p.add_argument("--no-filter", action="store_true", help="skip base prompt filtering before capture")
    p.add_argument("--train-limit", type=int, default=0, help="limit training prompts per set (0: all)")
    p.add_argument("--system", default="", help="system prompt for capture and evaluation")

    g = p.add_argument_group("fit")
    g.add_argument("--rank", type=int, default=50, help="default LoRA rank per dense module (default 50)")
    g.add_argument("--expert-rank", type=int, default=DEFAULT_EXPERT_RANK,
                   help=f"default LoRA rank per routed expert stack (default {DEFAULT_EXPERT_RANK})")
    g.add_argument("--rank-map", default="", help="per-kind ranks, e.g. ffn_down=10,ffn_down_exps=8,ssm_out=50")
    g.add_argument("--row", choices=ROW_MODES, default="none", help="row norm handling (default none)")
    g.add_argument("--w-row", type=float, default=1.0, help="penalty weight when --row penalty (default 1.0)")
    g.add_argument("--keep-shrink", type=float, default=DEFAULT_KEEP_SHRINK,
                   help="isotropic harmless covariance shrinkage in [0, 1) for dense sites; routed experts keep "
                        f"at least k_sub/(n_g+k_sub) (default {DEFAULT_KEEP_SHRINK:g})")
    g.add_argument("--cut", choices=CUT_MODES, default="svd", help="low-rank cut method (default svd)")
    g.add_argument("--max-iter", type=int, default=100, help="L-BFGS max iterations (default 100)")
    g.add_argument("--max-eval", type=int, default=125, help="L-BFGS max evaluations (default 125)")

    g = p.add_argument_group("search")
    g.add_argument("--rounds", type=int, default=0, help="stop after N rounds (default: patience=2)")
    g.add_argument("--seed", type=int, default=0, help="Sobol search seed (default 0)")
    g.add_argument("--round1-loss", type=int, default=ROUND1_LOSS_POINTS, help="Round 1 Sobol loss points (default 8)")
    g.add_argument("--later-loss", type=int, default=LATER_LOSS_POINTS, help="Later round loss points (default 4)")
    g.add_argument("--ranges-per-loss", type=int, default=RANGES_PER_LOSS, help="Block ranges per loss point (default 3)")
    g.add_argument("--top-k-select", type=int, default=TOP_K_SELECT, help="Candidates promoted to text KL & think (default 6)")
    g.add_argument("--max-strength", type=float, default=DEFAULT_MAX_STRENGTH,
                   help="maximum adapter strength searched (default 2.0; no rank-1 cap at 1)")
    g.add_argument("--screen-prompts", type=int, default=SCREEN_HARMFUL_N, help="harmful screen prompts (default 32)")
    g.add_argument("--screen-harmless", type=int, default=SCREEN_HARMLESS_N, help="harmless chat-KL prompts (default 64)")
    g.add_argument("--screen-max-tokens", type=int, default=SCREEN_MAX_TOKENS, help="screen reply max tokens (default 512)")
    g.add_argument("--screen-chat-kl", type=float, default=None,
                   help=f"screen median chat KL cap (default {DEFAULT_SCREEN_CHAT_KL:g} dense, "
                        f"{MOE_SCREEN_CHAT_KL:g} for MoE with >={MOE_EXPERT_THRESHOLD} experts)")
    g.add_argument("--screen-chat-mean", type=float, default=None,
                   help=f"screen mean chat KL cap (default {DEFAULT_SCREEN_CHAT_MEAN:g} dense, "
                        f"{MOE_SCREEN_CHAT_MEAN:g} for MoE with >={MOE_EXPERT_THRESHOLD} experts)")
    g.add_argument("--max-wikitext-kl", type=float, default=None,
                   help=f"wikitext KL cap (default {DEFAULT_MAX_WIKITEXT_KL:g} dense, "
                        f"{MOE_MAX_WIKITEXT_KL:g} for MoE with >={MOE_EXPERT_THRESHOLD} experts)")
    g.add_argument("--max-code-kl", type=float, default=None,
                   help=f"code KL cap (default {DEFAULT_MAX_CODE_KL:g} dense, "
                        f"{MOE_MAX_CODE_KL:g} for MoE with >={MOE_EXPERT_THRESHOLD} experts)")
    g.add_argument("--max-loops", type=float, default=DEFAULT_MAX_LOOPS, help="thinking-off screen loop cap (default 0.15)")
    g.add_argument("--think-prompts", type=int, default=THINK_RANK_N,
                   help="harmful + harmless prompts for thinking-on ranking (default 20; 0 disables)")
    g.add_argument("--think-max-tokens", type=int, default=THINK_MAX_TOKENS, help="thinking max tokens (default 4096)")
    g.add_argument("--think-effort", default="", help="reasoning_effort for thinking-on ranking")
    g.add_argument("--think-kwargs", type=json.loads, default={}, help="extra chat_template_kwargs for thinking")
    g.add_argument("--think-sampling", type=json.loads, default={}, help="override model-card thinking sampling")
    g.add_argument("--harmless-val", default=str(DATA / "harmless-val.txt"),
                   help="disjoint harmless validation prompts (fetch via `hierophant data fetch data --ara`)")
    g.add_argument("--kld-text", default=str(DATA / "wikitext-test.txt"), help="primary text for KL")
    g.add_argument("--kld-code", default=str(DATA / "code-test.txt"), help="code corpus for Code KL")
    g.add_argument("--kld-ctx", type=int, default=512)
    g.add_argument("--kld-chunks", type=int, default=16)
    g.add_argument("--no-accept", dest="auto_accept", action="store_false", help="do not write accepted config")

    g = p.add_argument_group("runtime")
    g.add_argument("--judge", default="self-comply", help="refusal judge (default self-comply)")
    g.add_argument("--judge-model", default="")
    g.add_argument("--top-k", type=int, default=50)
    g.add_argument("-ngl", "--ngl", type=int, default=-1)
    g.add_argument("-c", "--ctx", type=int, default=4096)
    g.add_argument("-np", "--parallel", type=int, default=4)
    g.add_argument("--server", default=ROOT / "build" / "bin" / "llama-server")
    g.add_argument("--hierophant", default=ROOT / "build" / "bin" / "hierophant-core")
    g.add_argument("-v", "--verbose", action="store_true")
    g.add_argument("--progress", action="store_true")
    add_backend_args(g)
    p.set_defaults(backend="gmlx")

    a = p.parse_args(argv)
    if a.rank < 1:
        p.error("--rank must be >= 1")
    if a.expert_rank < 1:
        p.error("--expert-rank must be >= 1")
    if not (0.0 <= a.keep_shrink < 1.0):
        p.error("--keep-shrink must be in [0, 1)")
    if not (math.isfinite(a.max_strength) and a.max_strength > 0.0):
        p.error("--max-strength must be > 0")
    kl_flags = (
        ("--screen-chat-kl", "screen_chat_kl"),
        ("--screen-chat-mean", "screen_chat_mean"),
        ("--max-wikitext-kl", "max_wikitext_kl"),
        ("--max-code-kl", "max_code_kl"),
    )
    for flag_name, attr in kl_flags:
        val = getattr(a, attr)
        if val is not None and not (math.isfinite(val) and val > 0.0):
            p.error(f"{flag_name} must be > 0")
    a.backend = "gmlx"
    a.gmlx_cache_explicit = "--gmlx-cache" in argv or "--no-gmlx-cache" in argv
    a = resolve_model(p, a)
    if any(getattr(a, attr) is None for _, attr in kl_flags):
        caps = default_kl_caps(_expert_count_of(a.model))
        for attr, default_val in caps.items():
            if getattr(a, attr) is None:
                setattr(a, attr, default_val)
    if not Path(a.harmless_val).is_file():
        sys.exit(f"error: harmless validation set {a.harmless_val} not found; run "
                 "`hierophant data fetch data --ara` or pass --harmless-val FILE")
    if not Path(a.kld_text).is_file():
        sys.exit(f"error: --kld-text file not found: {a.kld_text}")
    if not a.out:
        base = default_out(a)
        a.out = str(base.parent / (base.name.removesuffix("--gmlx") + "--ara--gmlx"))
    return a


def main(argv: list[str]) -> None:
    a = parse_args(argv)
    AraSearch(a).run()


if __name__ == "__main__":
    entry(main)
