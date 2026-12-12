#!/usr/bin/env python3
"""bake a LoRA strength multiplier into a GGUF adapter so it runs at default strength 1.0."""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
from array import array
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_lite import (
    KV_ARRAY,
    KV_F32,
    TYPE_F16,
    TYPE_F32,
    Reader,
    write as write_gguf,
)

_LORA_A = ".lora_a"
_LORA_B = ".lora_b"
_TOKEN_EMBD = "token_embd.weight"
_F32_MAX = 3.4028234663852886e38
_F16_MAX = 65504.0


def _is_num(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _f32_checked(value: float, label: str) -> float:
    """verify value is finite, positive, and representable in IEEE-754 float32."""
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError(f"{label} must be finite and > 0, got {value!r}")
    try:
        packed = struct.pack("<f", value)
    except OverflowError as e:
        raise ValueError(f"{label} overflows float32: {value!r}") from e
    (rounded,) = struct.unpack("<f", packed)
    if not (math.isfinite(rounded) and rounded > 0.0):
        raise ValueError(f"{label} underflows or overflows float32: {value!r}")
    return float(rounded)


def _pair_ranks(tensors: dict[str, dict]) -> list[int]:
    """infer per-module LoRA ranks from all lora_a/lora_b pairs in the GGUF."""
    a_by_base: dict[str, list[int]] = {}
    b_by_base: dict[str, list[int]] = {}
    for name, info in tensors.items():
        if name.endswith(_LORA_A):
            a_by_base[name[: -len(_LORA_A)]] = list(info["ne"])
        elif name.endswith(_LORA_B):
            b_by_base[name[: -len(_LORA_B)]] = list(info["ne"])
    bases = sorted(set(a_by_base) | set(b_by_base))
    if not bases:
        raise ValueError("adapter contains no .lora_a/.lora_b tensor pairs")
    ranks: list[int] = []
    for base in bases:
        a_ne = a_by_base.get(base)
        b_ne = b_by_base.get(base)
        if a_ne is None or b_ne is None:
            missing = _LORA_A if a_ne is None else _LORA_B
            raise ValueError(f"adapter tensor {base!r} is missing its {missing} half")
        if base == _TOKEN_EMBD:
            if len(a_ne) != 2 or len(b_ne) != 2 or a_ne[0] != b_ne[0]:
                raise ValueError(f"{base}: unexpected token_embd LoRA shapes a={a_ne}, b={b_ne}")
            rank = int(b_ne[0])
        elif len(a_ne) == 3 or len(b_ne) == 3:
            if len(a_ne) != 3 or len(b_ne) != 3 or a_ne[2] != b_ne[2] or a_ne[1] != b_ne[0]:
                raise ValueError(f"{base}: unexpected 3D expert LoRA shapes a={a_ne}, b={b_ne}")
            rank = int(b_ne[0])
        elif len(a_ne) == 1:
            if len(b_ne) not in (1, 2) or b_ne[0] != 1:
                raise ValueError(f"{base}: rank-1 lora_a {a_ne} does not match lora_b {b_ne}")
            rank = 1
        elif len(a_ne) == 2 and len(b_ne) in (1, 2) and a_ne[1] == b_ne[0]:
            rank = int(b_ne[0])
        else:
            raise ValueError(f"{base}: incompatible LoRA shapes a={a_ne}, b={b_ne}")
        if rank < 1:
            raise ValueError(f"{base}: invalid rank {rank}")
        ranks.append(rank)
    return ranks


def _scale_tensor_bytes(name: str, kind: int, raw: bytes, scale: float) -> bytes:
    """multiply an F32 or F16 tensor payload by scale, rejecting overflow and non-finite values."""
    if kind == TYPE_F32:
        vals = array("f")
        vals.frombytes(raw)
        out = array("f")
        for v in vals:
            sv = float(v) * scale
            if not math.isfinite(sv) or abs(sv) > _F32_MAX:
                raise ValueError(f"{name}: scaling by {scale:g} overflows float32")
            out.append(sv)
        return out.tobytes()
    if kind == TYPE_F16:
        n = len(raw) // 2
        vals = struct.unpack_from(f"<{n}e", raw, 0)
        scaled = []
        for v in vals:
            sv = float(v) * scale
            if not math.isfinite(sv) or abs(sv) > _F16_MAX:
                raise ValueError(f"{name}: scaling by {scale:g} overflows float16")
            scaled.append(sv)
        try:
            return struct.pack(f"<{n}e", *scaled)
        except OverflowError as e:
            raise ValueError(f"{name}: scaling by {scale:g} overflows float16") from e
    raise ValueError(
        f"{name}: cannot scale tensor directly for GGUF type {kind}; "
        "set a positive adapter.lora.alpha or convert tensors to F16/F32"
    )


def default_out_path(in_path: Path, scale: float) -> Path:
    """default output path beside the input adapter: <stem>-s<scale>.gguf."""
    return in_path.with_name(f"{in_path.stem}-s{scale:g}{in_path.suffix}")


def sidecar_out_path(out_gguf: Path) -> Path:
    """sidecar JSON path beside out_gguf without stripping decimal dots in the stem."""
    return Path(str(out_gguf).removesuffix(".gguf") + ".json")


def _rescaled_value(val: float, divisor: float) -> float:
    """divide a recorded scale by divisor, snapping values near 0.0 or 1.0 cleanly."""
    r = float(val) / divisor
    if abs(r) <= 1e-9:
        return 0.0
    if abs(r - 1.0) <= 1e-6:
        return 1.0
    return round(r, 6)


def _prepare_baked_sidecar(
    sidecar_in: Path, out_gguf: Path, scale: float, *, force: bool,
) -> tuple[Path, str]:
    """load, validate, and rescale a sidecar JSON before writing any files."""
    if not sidecar_in.is_file():
        raise FileNotFoundError(f"sidecar not found: {sidecar_in}")
    side = json.loads(sidecar_in.read_text())
    if not isinstance(side, dict):
        raise ValueError(f"sidecar {sidecar_in} must be a JSON object")
    out_side = sidecar_out_path(out_gguf)
    if out_side.is_dir():
        raise IsADirectoryError(f"sidecar output path is a directory: {out_side}")
    if out_side.exists() and not force:
        raise FileExistsError(f"sidecar output already exists: {out_side} (pass --force to overwrite)")

    updated = dict(side)
    prev_scale = side.get("scale")
    if _is_num(prev_scale) and math.isfinite(prev_scale) and prev_scale > 0.0:
        updated["scale"] = _rescaled_value(prev_scale, scale)
        if "unbaked_scale" not in updated:
            updated["unbaked_scale"] = float(prev_scale)
    else:
        updated["scale"] = 1.0

    prev_baked = side.get("baked_scale")
    if _is_num(prev_baked) and math.isfinite(prev_baked) and prev_baked > 0.0:
        updated["baked_scale"] = round(float(prev_baked) * scale, 6)
    else:
        updated["baked_scale"] = scale

    # Rescale eval.sweep points so downstream readers (e.g. publish.scores_at) match
    # the baked evaluation point instead of the unbaked scale=1.0 point.
    ev = side.get("eval")
    if isinstance(ev, dict) and isinstance(ev.get("sweep"), list):
        ev_copy = dict(ev)
        ev_copy["sweep"] = [
            {**pt, "scale": _rescaled_value(pt["scale"], scale)}
            if isinstance(pt, dict) and _is_num(pt.get("scale")) and math.isfinite(pt["scale"])
            else pt
            for pt in ev["sweep"]
        ]
        updated["eval"] = ev_copy

    return out_side, json.dumps(updated, indent=2) + "\n"


def bake_adapter(
    in_path: str | Path,
    scale: float,
    out_path: str | Path | None = None,
    *,
    force: bool = False,
    sidecar_path: str | Path | None = None,
) -> dict:
    """bake a positive strength multiplier into a LoRA GGUF so it runs at strength 1.0.

    When adapter.lora.alpha > 0 (standard for hierophant and PEFT LoRAs), multiplies
    adapter.lora.alpha by scale and copies every tensor's raw bytes verbatim (bit-exact
    for both 2D dense and 3D routed-expert stacks with zero float16 re-rounding).
    When adapter.lora.alpha == 0 (or missing), sets alpha = rank * scale if all modules
    share one rank, or scales lora_b tensors directly for mixed-rank zero-alpha adapters.
    """
    if not _is_num(scale):
        raise ValueError(f"scale must be a finite number > 0, got {scale!r}")
    scale = float(scale)
    if not (math.isfinite(scale) and scale > 0.0):
        raise ValueError(f"scale must be finite and > 0, got {scale!r}")

    src = Path(in_path)
    if not src.is_file():
        raise FileNotFoundError(f"adapter not found: {src}")
    dst = Path(out_path) if out_path is not None else default_out_path(src, scale)
    if dst.is_dir():
        raise IsADirectoryError(f"output path is a directory: {dst}")
    if dst.exists() and not force:
        raise FileExistsError(f"output already exists: {dst} (pass --force to overwrite)")

    r = Reader(src, data=True)
    a_type = r.kv.get("adapter.type")
    if a_type != "lora":
        raise ValueError(f"{src}: expected adapter.type='lora', found {a_type!r}")

    alpha_raw = r.kv.get("adapter.lora.alpha")
    if alpha_raw is None:
        old_alpha = 0.0
    elif _is_num(alpha_raw):
        old_alpha = float(alpha_raw)
        if not math.isfinite(old_alpha) or old_alpha < 0.0:
            raise ValueError(f"{src}: expected non-negative finite adapter.lora.alpha, found {alpha_raw!r}")
    else:
        raise ValueError(f"{src}: expected numeric adapter.lora.alpha, found {alpha_raw!r}")

    ranks = _pair_ranks(r.tensors)
    scale_b_tensors = False
    if old_alpha > 0.0:
        new_alpha = _f32_checked(old_alpha * scale, "adapter.lora.alpha")
        method = "alpha"
    elif len(set(ranks)) == 1:
        new_alpha = _f32_checked(float(ranks[0]) * scale, "adapter.lora.alpha")
        method = "alpha_from_zero"
    else:
        new_alpha = 0.0
        scale_b_tensors = True
        method = "tensor_b"

    sidecar_plan = (
        _prepare_baked_sidecar(Path(sidecar_path), dst, scale, force=force)
        if sidecar_path is not None else None
    )

    prev_baked_raw = r.kv.get("hierophant.baked_scale")
    if _is_num(prev_baked_raw) and math.isfinite(prev_baked_raw) and prev_baked_raw > 0:
        prev_baked = float(prev_baked_raw)
    else:
        prev_baked = 1.0
    cum_baked = _f32_checked(prev_baked * scale, "hierophant.baked_scale")

    kv_out: list[tuple] = []
    wrote_alpha = False
    wrote_baked = False
    for k, v in r.kv.items():
        if k == "adapter.lora.alpha":
            kv_out.append((k, KV_F32, new_alpha))
            wrote_alpha = True
            continue
        if k == "hierophant.baked_scale":
            kv_out.append((k, KV_F32, cum_baked))
            wrote_baked = True
            continue
        t = r.types[k]
        if t == KV_ARRAY:
            et = r.array_types[k]
            if et == KV_ARRAY:
                raise ValueError(f"{src}: nested GGUF array KV {k!r} is not supported")
            kv_out.append((k, t, (et, v)))
            continue
        kv_out.append((k, t, v))
        if k == "adapter.type" and not wrote_alpha and "adapter.lora.alpha" not in r.kv and new_alpha > 0.0:
            kv_out.append(("adapter.lora.alpha", KV_F32, new_alpha))
            wrote_alpha = True
    if not wrote_alpha and new_alpha > 0.0:
        kv_out.append(("adapter.lora.alpha", KV_F32, new_alpha))
    if not wrote_baked:
        kv_out.append(("hierophant.baked_scale", KV_F32, cum_baked))

    tensors_out = []
    for name, info in r.tensors.items():
        raw = r.raw(name)
        if scale_b_tensors and name.endswith(_LORA_B):
            raw = _scale_tensor_bytes(name, info["type"], raw, scale)
        tensors_out.append((name, info["ne"], info["type"], raw))

    dst.parent.mkdir(parents=True, exist_ok=True)
    pid = os.getpid()
    tmp = dst.with_name(f"{dst.name}.{pid}.tmp")
    tmp_s = None
    sidecar_out = None
    try:
        write_gguf(tmp, kv_out, tensors_out, preserve_dims=True)
        if sidecar_plan is not None:
            sidecar_out, side_text = sidecar_plan
            sidecar_out.parent.mkdir(parents=True, exist_ok=True)
            tmp_s = sidecar_out.with_name(f"{sidecar_out.name}.{pid}.tmp")
            tmp_s.write_text(side_text)
        os.replace(tmp, dst)
        if tmp_s is not None and sidecar_out is not None:
            os.replace(tmp_s, sidecar_out)
    except BaseException:
        tmp.unlink(missing_ok=True)
        if tmp_s is not None:
            tmp_s.unlink(missing_ok=True)
        raise

    return {
        "in_path": str(src),
        "out_path": str(dst),
        "scale": scale,
        "old_alpha": old_alpha,
        "new_alpha": new_alpha,
        "baked_scale": cum_baked,
        "method": method,
        "n_tensors": len(tensors_out),
        "sidecar_out": str(sidecar_out) if sidecar_out is not None else None,
    }


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="hierophant bake",
        description="Bake a LoRA strength multiplier into a GGUF adapter so it serves at default strength 1.0.",
    )
    p.add_argument("adapter", help="input LoRA GGUF file")
    p.add_argument("scale", type=float, help="positive strength multiplier to bake into the adapter (e.g. 2 or 1.55)")
    p.add_argument(
        "-o", "--out", default=None,
        help="output GGUF path (default: <stem>-s<scale>.gguf beside the input file)",
    )
    p.add_argument(
        "--sidecar", default=None,
        help="optional sidecar JSON to write beside the baked adapter with scale and sweep rescaled (default: none)",
    )
    p.add_argument(
        "-f", "--force", action="store_true",
        help="overwrite output file if it already exists, including in-place baking (default: false)",
    )
    return p.parse_args(argv)


def main(argv: list[str]) -> None:
    a = parse_args(argv)
    try:
        info = bake_adapter(
            a.adapter, a.scale, a.out, force=a.force, sidecar_path=a.sidecar,
        )
    except (OSError, ValueError, struct.error, json.JSONDecodeError) as e:
        sys.exit(f"error: {e}")
    print(
        f"baked {info['out_path']} (scale={info['scale']:g}, method={info['method']}, "
        f"alpha {info['old_alpha']:g} -> {info['new_alpha']:g}, "
        f"baked_scale={info['baked_scale']:g}, tensors={info['n_tensors']})",
        flush=True,
    )
    if info["sidecar_out"]:
        print(f"sidecar: {info['sidecar_out']}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
