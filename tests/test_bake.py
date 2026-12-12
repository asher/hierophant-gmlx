"""unit tests for `hierophant bake`: baking a LoRA strength multiplier into a GGUF adapter."""

import importlib.machinery
import importlib.util
import io
import json
import struct
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from common import CLI, ROOT, tmpdir

sys.path.insert(0, str(ROOT / "scripts"))


def _f16_bytes(values):
    return struct.pack(f"<{len(values)}e", *values)


def _write_mixed_lora(path: Path, *, alpha: float | None = 1.0, extra_kv=()):
    from gguf_lite import KV_F32, KV_STRING, TYPE_F16, write as write_gguf

    kv = [
        ("general.architecture", KV_STRING, "qwen3moe"),
        ("adapter.type", KV_STRING, "lora"),
    ]
    if alpha is not None:
        kv.append(("adapter.lora.alpha", KV_F32, float(alpha)))
    kv.extend(extra_kv)

    # Dense 2D: rank=5, in=6, out=4 -> a ne=[6, 5], b ne=[5, 4]
    a_2d = [((i * 7 + 3) % 11 - 5) * 0.1 for i in range(6 * 5)]
    b_2d = [((i * 5 + 1) % 9 - 4) * 0.1 for i in range(5 * 4)]
    # Expert 3D: n_experts=3, rank=2, in=8, out=4 -> a ne=[8, 2, 3], b ne=[2, 4, 3]
    a_3d = [((i * 3 + 2) % 13 - 6) * 0.05 for i in range(8 * 2 * 3)]
    b_3d = [((i * 11 + 1) % 7 - 3) * 0.05 for i in range(2 * 4 * 3)]
    tensors = [
        ("blk.1.attn_output.weight.lora_a", [6, 5], TYPE_F16, _f16_bytes(a_2d)),
        ("blk.1.attn_output.weight.lora_b", [5, 4], TYPE_F16, _f16_bytes(b_2d)),
        ("blk.1.ffn_down_exps.weight.lora_a", [8, 2, 3], TYPE_F16, _f16_bytes(a_3d)),
        ("blk.1.ffn_down_exps.weight.lora_b", [2, 4, 3], TYPE_F16, _f16_bytes(b_3d)),
    ]
    write_gguf(path, kv, tensors, preserve_dims=True)
    return path


class BakeAdapter(unittest.TestCase):
    def test_alpha_bake_mixed_2d_3d_is_byte_exact_and_preserves_array_kvs(self):
        from gguf_lite import KV_ARRAY, KV_STRING, KV_U32, Reader
        from hierophant_bake import bake_adapter

        d = tmpdir(self.addCleanup)
        src = _write_mixed_lora(
            d / "mixed.gguf",
            alpha=1.0,
            extra_kv=[
                ("general.tags", KV_ARRAY, (KV_STRING, ["ara", "abliteration"])),
                ("hierophant.layers", KV_ARRAY, (KV_U32, [17, 18, 35])),
                ("hierophant.empty_tags", KV_ARRAY, (KV_STRING, [])),
            ],
        )
        res = bake_adapter(src, 2.0)
        dst = Path(res["out_path"])
        self.assertEqual(dst, d / "mixed-s2.gguf")
        self.assertEqual(res["method"], "alpha")
        self.assertAlmostEqual(res["old_alpha"], 1.0, places=6)
        self.assertAlmostEqual(res["new_alpha"], 2.0, places=6)
        self.assertAlmostEqual(res["baked_scale"], 2.0, places=6)

        r_in = Reader(src)
        r_out = Reader(dst)
        self.assertAlmostEqual(r_out.kv["adapter.lora.alpha"], 2.0, places=6)
        self.assertAlmostEqual(r_out.kv["hierophant.baked_scale"], 2.0, places=6)
        self.assertEqual(r_out.kv["general.tags"], ["ara", "abliteration"])
        self.assertEqual(r_out.array_types["general.tags"], KV_STRING)
        self.assertEqual(r_out.kv["hierophant.layers"], [17, 18, 35])
        self.assertEqual(r_out.array_types["hierophant.layers"], KV_U32)
        self.assertEqual(r_out.kv["hierophant.empty_tags"], [])
        self.assertEqual(r_out.array_types["hierophant.empty_tags"], KV_STRING)
        self.assertEqual(list(r_out.tensors.keys()), list(r_in.tensors.keys()))
        for name in r_in.tensors:
            self.assertEqual(r_out.tensors[name]["ne"], r_in.tensors[name]["ne"])
            self.assertEqual(r_out.tensors[name]["type"], r_in.tensors[name]["type"])
            self.assertEqual(r_out.raw(name), r_in.raw(name))

        # Cumulative bake accumulates alpha and hierophant.baked_scale
        res2 = bake_adapter(dst, 1.5, d / "mixed-s3.gguf")
        r2 = Reader(d / "mixed-s3.gguf")
        self.assertAlmostEqual(r2.kv["adapter.lora.alpha"], 3.0, places=6)
        self.assertAlmostEqual(r2.kv["hierophant.baked_scale"], 3.0, places=6)
        self.assertAlmostEqual(res2["baked_scale"], 3.0, places=6)

    def test_rank1_1d_and_2d_preserve_dims_and_1row_lora_b(self):
        from gguf_lite import KV_F32, KV_STRING, TYPE_F16, Reader, write as write_gguf
        from hierophant_bake import bake_adapter

        d = tmpdir(self.addCleanup)
        src = d / "rank1.gguf"
        write_gguf(
            src,
            [
                ("general.architecture", KV_STRING, "qwen3"),
                ("adapter.type", KV_STRING, "lora"),
                ("adapter.lora.alpha", KV_F32, 1.0),
            ],
            [
                # ggml-stripped 1D rank-1 lora_a [in], 2D lora_b [1, out]
                ("blk.0.attn_output.weight.lora_a", [4], TYPE_F16, _f16_bytes([0.1, 0.2, 0.3, 0.4])),
                ("blk.0.attn_output.weight.lora_b", [1, 3], TYPE_F16, _f16_bytes([0.5, -0.5, 0.25])),
                # explicit 2D rank-1 lora_a [in, 1] preserved verbatim
                ("blk.1.attn_output.weight.lora_a", [4, 1], TYPE_F16, _f16_bytes([0.2, 0.1, -0.1, 0.3])),
                ("blk.1.attn_output.weight.lora_b", [1, 3], TYPE_F16, _f16_bytes([0.3, 0.2, 0.1])),
                # 1-row gate linear whose lora_b had its trailing 1 stripped ([r])
                ("blk.2.ffn_gate_shexp.weight.lora_a", [4, 2], TYPE_F16, _f16_bytes([0.1] * 8)),
                ("blk.2.ffn_gate_shexp.weight.lora_b", [2], TYPE_F16, _f16_bytes([0.5, -0.25])),
            ],
            preserve_dims=True,
        )
        dst = d / "rank1-baked.gguf"
        bake_adapter(src, 1.5, dst)
        r = Reader(dst)
        self.assertEqual(r.tensors["blk.0.attn_output.weight.lora_a"]["ne"], [4])
        self.assertEqual(r.tensors["blk.1.attn_output.weight.lora_a"]["ne"], [4, 1])
        self.assertEqual(r.tensors["blk.2.ffn_gate_shexp.weight.lora_b"]["ne"], [2])
        self.assertAlmostEqual(r.kv["adapter.lora.alpha"], 1.5, places=6)

    def test_zero_alpha_uniform_rank_sets_alpha_without_reencoding_tensors(self):
        from gguf_lite import KV_F32, KV_STRING, TYPE_F16, Reader, write as write_gguf
        from hierophant_bake import bake_adapter

        d = tmpdir(self.addCleanup)
        src = d / "uniform-z.gguf"
        a_bytes = _f16_bytes([0.25] * (4 * 3))
        b_bytes = _f16_bytes([0.5] * (3 * 5))
        write_gguf(
            src,
            [
                ("general.architecture", KV_STRING, "qwen3"),
                ("adapter.type", KV_STRING, "lora"),
                ("adapter.lora.alpha", KV_F32, 0.0),
            ],
            [
                ("blk.0.attn_output.weight.lora_a", [4, 3], TYPE_F16, a_bytes),
                ("blk.0.attn_output.weight.lora_b", [3, 5], TYPE_F16, b_bytes),
            ],
            preserve_dims=True,
        )
        res = bake_adapter(src, 1.5, d / "uniform-baked.gguf")
        self.assertEqual(res["method"], "alpha_from_zero")
        self.assertAlmostEqual(res["new_alpha"], 4.5, places=6)
        r = Reader(d / "uniform-baked.gguf")
        self.assertAlmostEqual(r.kv["adapter.lora.alpha"], 4.5, places=6)
        self.assertEqual(r.raw("blk.0.attn_output.weight.lora_a"), a_bytes)
        self.assertEqual(r.raw("blk.0.attn_output.weight.lora_b"), b_bytes)

    def test_zero_alpha_mixed_rank_scales_lora_b_tensors(self):
        from gguf_lite import Reader
        from hierophant_bake import bake_adapter

        d = tmpdir(self.addCleanup)
        src = _write_mixed_lora(d / "mixed-z.gguf", alpha=None)
        res = bake_adapter(src, 2.0, d / "mixed-z-baked.gguf")
        self.assertEqual(res["method"], "tensor_b")
        self.assertEqual(res["new_alpha"], 0.0)

        r_in = Reader(src)
        r_out = Reader(d / "mixed-z-baked.gguf")
        self.assertEqual(r_out.kv.get("adapter.lora.alpha", 0.0), 0.0)
        for name in r_in.tensors:
            if name.endswith(".lora_a"):
                self.assertEqual(r_out.raw(name), r_in.raw(name))
            else:
                orig_vals = r_in.tensor(name)
                baked_vals = r_out.tensor(name)
                self.assertEqual(len(orig_vals), len(baked_vals))
                for u, v in zip(orig_vals, baked_vals):
                    self.assertAlmostEqual(v, u * 2.0, places=2)

    def test_sidecar_rescales_scale_and_sweep_for_publish_and_handles_decimal_stems(self):
        from gguf_lite import Reader
        from hierophant_bake import bake_adapter, sidecar_out_path
        from hierophant_publish import scores_at

        d = tmpdir(self.addCleanup)
        src = _write_mixed_lora(d / "best.gguf", alpha=1.0)
        side_in = d / "best.json"
        side_in.write_text(json.dumps({
            "scale": 1.5,
            "method": "ara",
            "eval": {
                "refusals": {"base": 1.0, "adapted": 0.20, "n": 32},
                "kld": {"mean": 0.05},
                "sweep": [
                    {"scale": 0.0, "refusals": 1.0, "kld": 0.0, "kld_seq": 0.0},
                    {"scale": 1.0, "refusals": 0.60, "kld": 0.03, "kld_seq": 0.02},
                    {"scale": 1.5, "refusals": 0.20, "kld": 0.05, "kld_seq": 0.035},
                ],
            },
        }) + "\n")

        out = d / "baked.gguf"
        res = bake_adapter(src, 1.5, out, sidecar_path=side_in)
        self.assertEqual(res["sidecar_out"], str(d / "baked.json"))
        side_out = json.loads((d / "baked.json").read_text())
        self.assertEqual(side_out["scale"], 1.0)
        self.assertAlmostEqual(side_out["baked_scale"], 1.5, places=6)
        self.assertAlmostEqual(side_out["unbaked_scale"], 1.5, places=6)
        # publish.scores_at must pick the original 1.5 point (now scale=1.0), NOT the unbaked 1.0 point
        picked = scores_at(side_out)
        self.assertAlmostEqual(picked["refusals"], 0.20, places=6)
        self.assertAlmostEqual(picked["kld_seq"], 0.035, places=6)

        # Partial bake + second bake preserves remaining scale and accumulates baked_scale
        out_p1 = d / "partial1.gguf"
        bake_adapter(src, 1.2, out_p1, sidecar_path=side_in)
        side_p1 = json.loads((d / "partial1.json").read_text())
        self.assertAlmostEqual(side_p1["scale"], 1.25, places=6)
        self.assertAlmostEqual(side_p1["baked_scale"], 1.2, places=6)
        out_p2 = d / "partial2.gguf"
        bake_adapter(out_p1, 1.25, out_p2, sidecar_path=d / "partial1.json")
        side_p2 = json.loads((d / "partial2.json").read_text())
        self.assertEqual(side_p2["scale"], 1.0)
        self.assertAlmostEqual(side_p2["baked_scale"], 1.5, places=6)
        self.assertAlmostEqual(scores_at(side_p2)["refusals"], 0.20, places=6)

        # Output without .gguf suffix keeps decimal dots intact in sidecar filename
        self.assertEqual(sidecar_out_path(d / "adapter-s1.55"), d / "adapter-s1.55.json")
        no_ext = d / "adapter-s1.55"
        res_noext = bake_adapter(src, 1.55, no_ext, sidecar_path=side_in)
        self.assertEqual(res_noext["sidecar_out"], str(d / "adapter-s1.55.json"))
        self.assertTrue((d / "adapter-s1.55.json").is_file())

        # Existing sidecar without --force fails BEFORE writing output GGUF
        existing_side_gguf = d / "guarded.gguf"
        (d / "guarded.json").write_text("{}\n")
        with self.assertRaises(FileExistsError):
            bake_adapter(src, 1.5, existing_side_gguf, sidecar_path=side_in)
        self.assertFalse(existing_side_gguf.exists())

        # Existing GGUF without --force fails; in-place with --force updates atomically
        with self.assertRaises(FileExistsError):
            bake_adapter(src, 1.55, out)
        bake_adapter(src, 2.0, src, force=True)
        self.assertAlmostEqual(Reader(src).kv["adapter.lora.alpha"], 2.0, places=6)

        # Missing sidecar fails before writing output GGUF and leaves no .tmp files
        missing_out = d / "should-not-exist.gguf"
        with self.assertRaises(FileNotFoundError):
            bake_adapter(src, 1.5, missing_out, sidecar_path=d / "no-such.json")
        self.assertFalse(missing_out.exists())
        self.assertEqual(list(d.glob("*.tmp")), [])

    def test_validation_rejects_bad_inputs_and_cleans_up(self):
        from gguf_lite import KV_ARRAY, KV_BOOL, KV_F32, KV_STRING, KV_U32, TYPE_BF16, TYPE_F16, TYPE_F32, Reader, write as write_gguf
        from hierophant_bake import bake_adapter

        d = tmpdir(self.addCleanup)
        src = _write_mixed_lora(d / "ok.gguf", alpha=1.0)
        for bad_scale in (0.0, -1.0, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                bake_adapter(src, bad_scale, d / "out.gguf")
        with self.assertRaises(ValueError):
            bake_adapter(src, 1e39, d / "out-ovf.gguf")
        with self.assertRaises(FileNotFoundError):
            bake_adapter(d / "missing.gguf", 2.0, d / "out.gguf")

        # Output or sidecar path being an existing directory is rejected upfront
        out_dir = d / "a-dir"
        out_dir.mkdir()
        with self.assertRaises(IsADirectoryError):
            bake_adapter(src, 2.0, out_dir, force=True)
        side_dir = d / "side-dir.json"
        side_dir.mkdir()
        side_src = d / "s.json"
        side_src.write_text('{"scale": 2.0}\n')
        with self.assertRaises(IsADirectoryError):
            bake_adapter(src, 2.0, d / "side-dir.gguf", force=True, sidecar_path=side_src)
        self.assertFalse((d / "side-dir.gguf").exists())

        non_lora = d / "not-lora.gguf"
        write_gguf(
            non_lora,
            [("general.architecture", KV_STRING, "qwen3"), ("adapter.type", KV_STRING, "other")],
            [("x", [2], TYPE_F32, struct.pack("<2f", 1.0, 2.0))],
        )
        with self.assertRaisesRegex(ValueError, "adapter.type='lora'"):
            bake_adapter(non_lora, 2.0, d / "out.gguf")

        # Empty adapter and unpaired lora_a rejected
        empty_lora = d / "empty.gguf"
        write_gguf(empty_lora, [("general.architecture", KV_STRING, "qwen3"), ("adapter.type", KV_STRING, "lora")], [])
        with self.assertRaisesRegex(ValueError, "no .lora_a/.lora_b"):
            bake_adapter(empty_lora, 2.0, d / "out.gguf")

        unpaired = d / "unpaired.gguf"
        write_gguf(
            unpaired,
            [("general.architecture", KV_STRING, "qwen3"), ("adapter.type", KV_STRING, "lora")],
            [("blk.0.attn_output.weight.lora_a", [4, 2], TYPE_F16, _f16_bytes([0.1] * 8))],
            preserve_dims=True,
        )
        with self.assertRaisesRegex(ValueError, "missing its .lora_b"):
            bake_adapter(unpaired, 2.0, d / "out.gguf")

        # Negative, bool, or array adapter.lora.alpha rejected cleanly
        neg_alpha = _write_mixed_lora(d / "neg.gguf", alpha=-1.0)
        with self.assertRaisesRegex(ValueError, "non-negative"):
            bake_adapter(neg_alpha, 2.0, d / "out.gguf")

        bool_alpha = _write_mixed_lora(d / "bool-alpha.gguf", alpha=None, extra_kv=[("adapter.lora.alpha", KV_BOOL, True)])
        with self.assertRaisesRegex(ValueError, "numeric adapter.lora.alpha"):
            bake_adapter(bool_alpha, 2.0, d / "out.gguf")

        arr_alpha = _write_mixed_lora(
            d / "arr-alpha.gguf", alpha=None,
            extra_kv=[("adapter.lora.alpha", KV_ARRAY, (KV_F32, [1.0]))],
        )
        with self.assertRaisesRegex(ValueError, "numeric adapter.lora.alpha"):
            bake_adapter(arr_alpha, 2.0, d / "out.gguf")

        # Malformed array hierophant.baked_scale replaced cleanly without duplicate key
        arr_baked = _write_mixed_lora(
            d / "arr-baked.gguf", alpha=1.0,
            extra_kv=[("hierophant.baked_scale", KV_ARRAY, (KV_F32, [1.0]))],
        )
        bake_adapter(arr_baked, 2.0, d / "arr-baked-out.gguf")
        r_ab = Reader(d / "arr-baked-out.gguf")
        self.assertAlmostEqual(r_ab.kv["hierophant.baked_scale"], 2.0, places=6)

        # Invalid general.alignment rejected cleanly by write_gguf
        with self.assertRaisesRegex(ValueError, "general.alignment"):
            write_gguf(d / "bad-align.gguf", [("general.alignment", KV_U32, 0)], [])

        # F32 and F16 overflow when scaling mixed-rank zero-alpha lora_b
        ovf_z = d / "ovf-z.gguf"
        write_gguf(
            ovf_z,
            [("general.architecture", KV_STRING, "qwen3moe"), ("adapter.type", KV_STRING, "lora")],
            [
                ("blk.0.attn_output.weight.lora_a", [2, 2], TYPE_F32, struct.pack("<4f", 1, 0, 0, 1)),
                ("blk.0.attn_output.weight.lora_b", [2, 2], TYPE_F32, struct.pack("<4f", 1, 0, 0, 1)),
                ("blk.0.ffn_down_exps.weight.lora_a", [2, 1, 2], TYPE_F32, struct.pack("<4f", 1, 1, 1, 1)),
                ("blk.0.ffn_down_exps.weight.lora_b", [1, 2, 2], TYPE_F32, struct.pack("<4f", 1e38, 0, 0, 1)),
            ],
            preserve_dims=True,
        )
        with self.assertRaisesRegex(ValueError, "overflows float32"):
            bake_adapter(ovf_z, 10.0, d / "out.gguf")

        ovf_f16 = d / "ovf-f16.gguf"
        write_gguf(
            ovf_f16,
            [("general.architecture", KV_STRING, "qwen3moe"), ("adapter.type", KV_STRING, "lora")],
            [
                ("blk.0.attn_output.weight.lora_a", [2, 2], TYPE_F16, _f16_bytes([1, 0, 0, 1])),
                ("blk.0.attn_output.weight.lora_b", [2, 2], TYPE_F16, _f16_bytes([1, 0, 0, 1])),
                ("blk.0.ffn_down_exps.weight.lora_a", [2, 1, 2], TYPE_F16, _f16_bytes([1, 1, 1, 1])),
                ("blk.0.ffn_down_exps.weight.lora_b", [1, 2, 2], TYPE_F16, _f16_bytes([40000, 0, 0, 1])),
            ],
            preserve_dims=True,
        )
        with self.assertRaisesRegex(ValueError, "overflows float16"):
            bake_adapter(ovf_f16, 2.0, d / "out.gguf")

        # BF16 tensors pass through verbatim when alpha > 0, but reject mixed-rank zero-alpha direct scaling
        bf16_alpha = d / "bf16-alpha.gguf"
        bf_payload = b"\x80\x3f" * 4  # 1.0 in bf16 x 4
        write_gguf(
            bf16_alpha,
            [
                ("general.architecture", KV_STRING, "qwen3moe"),
                ("adapter.type", KV_STRING, "lora"),
                ("adapter.lora.alpha", KV_F32, 1.0),
            ],
            [
                ("blk.0.attn_output.weight.lora_a", [2, 2], TYPE_BF16, bf_payload),
                ("blk.0.attn_output.weight.lora_b", [2, 2], TYPE_BF16, bf_payload),
            ],
            preserve_dims=True,
        )
        bake_adapter(bf16_alpha, 2.0, d / "bf16-alpha-baked.gguf")
        self.assertEqual(Reader(d / "bf16-alpha-baked.gguf").raw("blk.0.attn_output.weight.lora_b"), bf_payload)

        bf16_zero = d / "bf16-zero.gguf"
        write_gguf(
            bf16_zero,
            [("general.architecture", KV_STRING, "qwen3moe"), ("adapter.type", KV_STRING, "lora")],
            [
                ("blk.0.attn_output.weight.lora_a", [2, 2], TYPE_BF16, bf_payload),
                ("blk.0.attn_output.weight.lora_b", [2, 2], TYPE_BF16, bf_payload),
                ("blk.0.ffn_down_exps.weight.lora_a", [2, 1, 2], TYPE_BF16, bf_payload),
                ("blk.0.ffn_down_exps.weight.lora_b", [1, 2, 2], TYPE_BF16, bf_payload),
            ],
            preserve_dims=True,
        )
        with self.assertRaisesRegex(ValueError, "cannot scale tensor directly"):
            bake_adapter(bf16_zero, 2.0, d / "bf16-zero-baked.gguf")

    def test_gmlx_loader_exact_equivalence_all_paths_and_shapes(self):
        try:
            import mlx.core as mx
            from gmlx.load.adapter import load_lora_adapter
        except ImportError:
            self.skipTest("gmlx/mlx not installed")

        from gguf_lite import KV_F32, KV_STRING, TYPE_F16, write as write_gguf
        from hierophant_bake import bake_adapter

        d = tmpdir(self.addCleanup)

        # 1. alpha > 0 with 2D dense, 3D expert, token_embd, and shared-input split pair
        full = d / "full.gguf"
        write_gguf(
            full,
            [
                ("general.architecture", KV_STRING, "qwen4exp"),
                ("adapter.type", KV_STRING, "lora"),
                ("adapter.lora.alpha", KV_F32, 1.0),
            ],
            [
                ("token_embd.weight.lora_a", [3, 12], TYPE_F16, _f16_bytes([0.1 * ((i % 7) - 3) for i in range(36)])),
                ("token_embd.weight.lora_b", [3, 6], TYPE_F16, _f16_bytes([0.1 * ((i % 5) - 2) for i in range(18)])),
                ("blk.1.attn_output.weight.lora_a", [6, 5], TYPE_F16, _f16_bytes([0.1 * ((i % 9) - 4) for i in range(30)])),
                ("blk.1.attn_output.weight.lora_b", [5, 4], TYPE_F16, _f16_bytes([0.1 * ((i % 7) - 3) for i in range(20)])),
                ("blk.1.ffn_down_exps.weight.lora_a", [8, 2, 3], TYPE_F16, _f16_bytes([0.05 * ((i % 11) - 5) for i in range(48)])),
                ("blk.1.ffn_down_exps.weight.lora_b", [2, 4, 3], TYPE_F16, _f16_bytes([0.05 * ((i % 7) - 3) for i in range(24)])),
                ("blk.0.ssm_beta_alpha.weight.lora_a", [6, 4], TYPE_F16, _f16_bytes([0.1 * ((i % 5) - 2) for i in range(24)])),
                ("blk.0.ssm_beta_alpha.weight.lora_b", [4, 8], TYPE_F16, _f16_bytes([0.1 * ((i % 7) - 3) for i in range(32)])),
            ],
            preserve_dims=True,
        )
        full_baked = d / "full-baked.gguf"
        bake_adapter(full, 2.0, full_baked)
        p_orig = load_lora_adapter(str(full), base_arch="qwen4exp")
        p_baked = load_lora_adapter(str(full_baked), base_arch="qwen4exp")
        self.assertEqual(set(p_orig.modules), set(p_baked.modules))
        self.assertTrue(any(m.split is not None for m in p_baked.modules.values()))
        for path, m_orig in p_orig.modules.items():
            m_baked = p_baked.modules[path]
            self.assertEqual(m_baked.rank, m_orig.rank)
            self.assertEqual(m_baked.experts, m_orig.experts)
            self.assertEqual(m_baked.embedding, m_orig.embedding)
            self.assertEqual(m_baked.split, m_orig.split)
            self.assertEqual(m_baked.scale * 1.0, m_orig.scale * 2.0)
            self.assertEqual(float(mx.max(mx.abs(m_baked.a - m_orig.a)).item()), 0.0)
            self.assertEqual(float(mx.max(mx.abs(m_baked.b - m_orig.b)).item()), 0.0)

        # 2. alpha_from_zero path (uniform rank=3, alpha=0) -> bit-exact
        uz = d / "uz.gguf"
        write_gguf(
            uz,
            [("general.architecture", KV_STRING, "qwen3"), ("adapter.type", KV_STRING, "lora")],
            [
                ("blk.0.attn_output.weight.lora_a", [6, 3], TYPE_F16, _f16_bytes([0.1 * ((i % 5) - 2) for i in range(18)])),
                ("blk.0.attn_output.weight.lora_b", [3, 4], TYPE_F16, _f16_bytes([0.2 * ((i % 7) - 3) for i in range(12)])),
            ],
            preserve_dims=True,
        )
        uz_baked = d / "uz-baked.gguf"
        self.assertEqual(bake_adapter(uz, 1.5, uz_baked)["method"], "alpha_from_zero")
        pu_orig = load_lora_adapter(str(uz), base_arch="qwen3")
        pu_baked = load_lora_adapter(str(uz_baked), base_arch="qwen3")
        for path, m_orig in pu_orig.modules.items():
            m_baked = pu_baked.modules[path]
            self.assertAlmostEqual(m_baked.scale * 1.0, m_orig.scale * 1.5, places=6)
            self.assertEqual(float(mx.max(mx.abs(m_baked.a - m_orig.a)).item()), 0.0)
            self.assertEqual(float(mx.max(mx.abs(m_baked.b - m_orig.b)).item()), 0.0)

        # 3. tensor_b path (mixed rank, alpha=0) -> exact delta parity
        mz = _write_mixed_lora(d / "mz.gguf", alpha=None)
        mz_baked = d / "mz-baked.gguf"
        self.assertEqual(bake_adapter(mz, 2.0, mz_baked)["method"], "tensor_b")
        pm_orig = load_lora_adapter(str(mz), base_arch="qwen3moe")
        pm_baked = load_lora_adapter(str(mz_baked), base_arch="qwen3moe")
        for path, m_orig in pm_orig.modules.items():
            m_baked = pm_baked.modules[path]
            self.assertEqual(m_baked.scale, 1.0)
            self.assertEqual(float(mx.max(mx.abs(m_baked.a - m_orig.a)).item()), 0.0)
            self.assertLess(float(mx.max(mx.abs(m_baked.b - m_orig.b * 2.0)).item()), 1e-3)

    def test_cli_dispatch_main_and_error_exit(self):
        from gguf_lite import Reader
        from hierophant_bake import main as bake_main

        loader = importlib.machinery.SourceFileLoader("hierophant_cli_bake", str(CLI))
        spec = importlib.util.spec_from_loader(loader.name, loader)
        cli = importlib.util.module_from_spec(spec)
        loader.exec_module(cli)

        cmd = cli.command_line(["bake", "in.gguf", "2", "-o", "out.gguf"])
        self.assertEqual(Path(cmd[2]).name, "hierophant_bake.py")
        self.assertEqual(cmd[3:], ["in.gguf", "2", "-o", "out.gguf"])

        d = tmpdir(self.addCleanup)
        src = _write_mixed_lora(d / "cli.gguf", alpha=1.0)
        dst = d / "cli-baked.gguf"
        buf = io.StringIO()
        with redirect_stdout(buf):
            bake_main([str(src), "2", "-o", str(dst)])
        self.assertIn("method=alpha", buf.getvalue())
        self.assertAlmostEqual(Reader(dst).kv["adapter.lora.alpha"], 2.0, places=6)

        with self.assertRaises(SystemExit) as cm:
            bake_main([str(d / "no-such.gguf"), "2"])
        self.assertIn("error:", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
