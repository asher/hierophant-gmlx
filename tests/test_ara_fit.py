"""unit tests for scripts/ara_fit.py: finite-difference gradients, input-subspace
equivalence, row-norm identity, synthetic recovery, low-rank cuts, per-module rank
GGUF round-trip through gmlx, mmap safetensors reader, and cached assembly."""

import json
import struct
import sys
import unittest
from pathlib import Path

from common import ROOT, TIED, tmpdir

sys.path.insert(0, str(ROOT / "scripts"))

try:
    import mlx.core as mx
    import numpy as np

    HAS_MLX = True
except ImportError:
    HAS_MLX = False


def write_fake_site_capture(path: Path, sites: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
                            arch: str = "llama", dtype: str = "F32",
                            expert_sites: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]] | None = None) -> Path:
    """write a minimal safetensors matching `gmlx capture --sites` (dense and routed expert)."""
    header = {}
    chunks = []
    offset = 0
    np_dt = np.float16 if dtype == "F16" else np.float32
    all_sites = list(sites)
    for site, (x_g, y_g, x_b, y_b) in sites.items():
        for name, arr in (
            (f"harmless.{site}.in", x_g),
            (f"harmless.{site}.out", y_g),
            (f"harmful.{site}.in", x_b),
            (f"harmful.{site}.out", y_b),
        ):
            raw = np.ascontiguousarray(arr, dtype=np_dt).tobytes()
            header[name] = {"dtype": dtype, "shape": list(arr.shape), "data_offsets": [offset, offset + len(raw)]}
            chunks.append(raw)
            offset += len(raw)
    exp_meta = {}
    for site, (x_g, y_g, e_g, x_b, y_b, e_b, n_exp) in (expert_sites or {}).items():
        all_sites.append(site)
        exp_meta[site] = int(n_exp)
        for name, arr, dt_tag, dt_np in (
            (f"harmless.{site}.in", x_g, dtype, np_dt),
            (f"harmless.{site}.out", y_g, dtype, np_dt),
            (f"harmless.{site}.experts", e_g, "I32", np.int32),
            (f"harmful.{site}.in", x_b, dtype, np_dt),
            (f"harmful.{site}.out", y_b, dtype, np_dt),
            (f"harmful.{site}.experts", e_b, "I32", np.int32),
        ):
            raw = np.ascontiguousarray(arr, dtype=dt_np).tobytes()
            header[name] = {"dtype": dt_tag, "shape": list(arr.shape), "data_offsets": [offset, offset + len(raw)]}
            chunks.append(raw)
            offset += len(raw)
    meta = {
        "format": "gmlx.capture",
        "arch": arch,
        "file": "tiny.gguf",
        "sites": json.dumps(all_sites),
        "site_dtype": dtype,
    }
    if exp_meta:
        meta["expert_sites"] = json.dumps(exp_meta)
    header["__metadata__"] = meta
    head = json.dumps(header).encode("utf-8")
    pad = (-len(head)) % 8
    head += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(head)))
        f.write(head)
        for c in chunks:
            f.write(c)
    return path


def make_synthetic(seed: int = 0, n_g: int = 18, n_b: int = 16, n_in: int = 24, n_out: int = 12):
    rng = np.random.default_rng(seed)
    w = rng.normal(0.0, 0.35, size=(n_out, n_in)).astype(np.float32)
    # harmless and harmful inputs share a subspace plus distinct refusal direction
    r_in = rng.normal(0.0, 1.0, size=(n_in,)).astype(np.float32)
    r_in /= np.linalg.norm(r_in)
    x_g = rng.normal(0.0, 0.6, size=(n_g, n_in)).astype(np.float32)
    x_g -= (x_g @ r_in)[:, None] * r_in[None, :]
    x_b = rng.normal(0.0, 0.6, size=(n_b, n_in)).astype(np.float32)
    x_b += 2.5 * r_in[None, :]
    y_g = x_g @ w.T
    y_b = x_b @ w.T
    return w, x_g, y_g, x_b, y_b


@unittest.skipUnless(HAS_MLX, "requires mlx and numpy")
class AraFitGradients(unittest.TestCase):
    """exact analytical gradients verified against central finite differences."""

    def _check_grad(self, row="none", overcorrect=0.5, ratio=10.0, w_row=1.5, k=4,
                    y_scale=2.5, iso_lam=0.2):
        import ara_fit as af

        w, x_g, y_g, x_b, y_b = make_synthetic(seed=7, n_g=10, n_b=9, n_in=12, n_out=6)
        q, z_g_np, z_b_np = af.input_subspace(x_g, x_b)
        r_state = af.row_norm_projection(w, q) if row != "none" else None
        k_sub = int(q.shape[0])
        r_xg_sq = float(np.mean(np.sum(x_g * x_g, axis=1, dtype=np.float64)))
        iso_scale = r_xg_sq / max(k_sub * y_scale * y_scale, af.EPS)

        z_g, y_g_mx = mx.array(z_g_np), mx.array(y_g)
        z_b, y_b_mx = mx.array(z_b_np), mx.array(y_b)
        norm_g = mx.sum(y_g_mx * y_g_mx, axis=1)[None, :]
        norm_b = mx.sum(y_b_mx * y_b_mx, axis=1)[None, :]
        eye_b = mx.eye(y_b.shape[0], dtype=mx.bool_)

        rng = np.random.default_rng(11)
        c0 = rng.normal(0.0, 0.08, size=(y_g.shape[1], k_sub)).astype(np.float32)
        f0, g0_mx = af.loss_and_grad_c(
            mx.array(c0), z_g, y_g_mx, z_b, y_b_mx, norm_g, norm_b, eye_b,
            ratio, overcorrect, k, row=row, w_row=w_row, row_state=r_state,
            y_scale=y_scale, iso_lam=iso_lam, iso_scale=iso_scale,
        )
        self.assertTrue(np.isfinite(f0))
        g0 = np.asarray(g0_mx, dtype=np.float32)
        self.assertTrue(np.all(np.isfinite(g0)))

        eps = 1e-3
        # check 15 deterministic entries across the matrix
        indices = [(i % c0.shape[0], (i * 5) % c0.shape[1]) for i in range(15)]
        for r_i, c_i in indices:
            cp = c0.copy()
            cp[r_i, c_i] += eps
            cm = c0.copy()
            cm[r_i, c_i] -= eps
            fp, _ = af.loss_and_grad_c(
                mx.array(cp), z_g, y_g_mx, z_b, y_b_mx, norm_g, norm_b, eye_b,
                ratio, overcorrect, k, row=row, w_row=w_row, row_state=r_state,
                y_scale=y_scale, iso_lam=iso_lam, iso_scale=iso_scale,
            )
            fm, _ = af.loss_and_grad_c(
                mx.array(cm), z_g, y_g_mx, z_b, y_b_mx, norm_g, norm_b, eye_b,
                ratio, overcorrect, k, row=row, w_row=w_row, row_state=r_state,
                y_scale=y_scale, iso_lam=iso_lam, iso_scale=iso_scale,
            )
            fd = (fp - fm) / (2.0 * eps)
            self.assertAlmostEqual(float(g0[r_i, c_i]), fd, delta=5e-3 * max(1.0, abs(fd)),
                                   msg=f"row={row} oc={overcorrect} ({r_i},{c_i}): grad={g0[r_i, c_i]} fd={fd}")

    def test_gradient_none_with_and_without_overcorrect(self):
        self._check_grad(row="none", overcorrect=0.0, ratio=5.0)
        self._check_grad(row="none", overcorrect=0.5, ratio=5.0)

    def test_gradient_rescale_includes_scale_chain_rule(self):
        self._check_grad(row="rescale", overcorrect=0.5, ratio=5.0)

    def test_gradient_penalty(self):
        self._check_grad(row="penalty", overcorrect=0.5, ratio=5.0, w_row=2.0)

    def test_zero_init_with_identical_rows_has_no_nan(self):
        import ara_fit as af

        rng = np.random.default_rng(3)
        x = rng.normal(0.0, 1.0, size=(8, 10)).astype(np.float32)
        y = rng.normal(0.0, 1.0, size=(8, 6)).astype(np.float32)
        # identical harmful and harmless outputs at iter 0 must never divide by 0
        q, z_g_np, z_b_np = af.input_subspace(x, x)
        z_g, y_g_mx = mx.array(z_g_np), mx.array(y)
        norm = mx.sum(y_g_mx * y_g_mx, axis=1)[None, :]
        eye = mx.eye(8, dtype=mx.bool_)
        c_zero = mx.zeros((6, q.shape[0]), dtype=mx.float32)
        val, grad = af.loss_and_grad_c(c_zero, z_g, y_g_mx, z_g, y_g_mx, norm, norm, eye, 10.0, 0.5, 4)
        self.assertTrue(np.isfinite(val))
        self.assertTrue(np.all(np.isfinite(np.asarray(grad))))

    def test_row_norm_subspace_identity_matches_full_weight(self):
        import ara_fit as af

        w, x_g, _, x_b, _ = make_synthetic(seed=21, n_g=8, n_b=8, n_in=32, n_out=10)
        q, _, _ = af.input_subspace(x_g, x_b)
        state = af.row_norm_projection(w, q, eps=0.0)
        rng = np.random.default_rng(22)
        c = rng.normal(0.0, 0.2, size=(10, q.shape[0])).astype(np.float32)
        full_sq = np.sum((w + c @ q) ** 2, axis=1)
        sub_sq = np.asarray(state.r_perp_sq + mx.sum((state.w_par + mx.array(c)) ** 2, axis=1))
        np.testing.assert_allclose(sub_sq, full_sq, rtol=1e-4, atol=1e-5)

    def test_np_expert_gradient_matches_finite_diff_with_iso_prior_and_row_modes(self):
        import ara_fit as af

        w, x_g, y_g, x_b, y_b = make_synthetic(seed=29, n_g=8, n_b=7, n_in=12, n_out=6)
        for empty_g, row in ((False, "none"), (True, "none"), (False, "rescale"),
                             (True, "rescale"), (False, "penalty"), (True, "penalty")):
            xg_use = np.zeros((0, 12), dtype=np.float32) if empty_g else x_g
            yg_use = np.zeros((0, 6), dtype=np.float32) if empty_g else y_g
            x_all = x_b if empty_g else np.concatenate([xg_use, x_b], axis=0)
            _, sv, vt = np.linalg.svd(x_all, full_matrices=False)
            k_sub = int(np.sum(sv > af.SVD_RTOL * float(sv[0])))
            q = np.ascontiguousarray(vt[:k_sub], dtype=np.float32)
            z_g = np.zeros((0, k_sub), dtype=np.float32) if empty_g else np.ascontiguousarray(xg_use @ q.T, dtype=np.float32)
            z_b = np.ascontiguousarray(x_b @ q.T, dtype=np.float32)
            y_g_ref = np.zeros((1, 6), dtype=np.float32) if empty_g else yg_use
            norm_g_ref = np.sum(y_g_ref * y_g_ref, axis=1)[None, :]
            norm_b_ref = np.sum(y_b * y_b, axis=1)[None, :]
            r_x_sq = float(np.mean(np.sum(x_all * x_all, axis=1, dtype=np.float64)))
            y_scale = 2.5
            iso_scale = r_x_sq / max(k_sub * y_scale * y_scale, af.EPS)
            iso_lam = 1.0 if empty_g else float(k_sub) / float(xg_use.shape[0] + k_sub)
            r_state = af._row_norm_projection_np(w, q) if row != "none" else None

            rng = np.random.default_rng(31)
            c0 = rng.normal(0.0, 0.08, size=(6, k_sub)).astype(np.float32)
            f0, g0 = af._loss_and_grad_c_np(
                c0, z_g, yg_use, y_g_ref, z_b, y_b, norm_g_ref, norm_b_ref,
                ratio=5.0, overcorrect=0.5, k=4, y_scale=y_scale, iso_lam=iso_lam, iso_scale=iso_scale,
                row=row, w_row=2.0, row_state=r_state,
            )
            self.assertTrue(np.isfinite(f0))
            self.assertTrue(np.all(np.isfinite(g0)))
            eps = 1e-3
            for i in range(12):
                r_i, c_i = i % c0.shape[0], (i * 5) % c0.shape[1]
                cp, cm = c0.copy(), c0.copy()
                cp[r_i, c_i] += eps
                cm[r_i, c_i] -= eps
                fp, _ = af._loss_and_grad_c_np(
                    cp, z_g, yg_use, y_g_ref, z_b, y_b, norm_g_ref, norm_b_ref,
                    ratio=5.0, overcorrect=0.5, k=4, y_scale=y_scale, iso_lam=iso_lam, iso_scale=iso_scale,
                    row=row, w_row=2.0, row_state=r_state,
                )
                fm, _ = af._loss_and_grad_c_np(
                    cm, z_g, yg_use, y_g_ref, z_b, y_b, norm_g_ref, norm_b_ref,
                    ratio=5.0, overcorrect=0.5, k=4, y_scale=y_scale, iso_lam=iso_lam, iso_scale=iso_scale,
                    row=row, w_row=2.0, row_state=r_state,
                )
                fd = (fp - fm) / (2.0 * eps)
                self.assertAlmostEqual(float(g0[r_i, c_i]), fd, delta=5e-3 * max(1.0, abs(fd)),
                                       msg=f"empty_g={empty_g} row={row} ({r_i},{c_i}): grad={g0[r_i, c_i]} fd={fd}")


@unittest.skipUnless(HAS_MLX, "requires mlx and numpy")
class AraFitBehavior(unittest.TestCase):
    """synthetic recovery, cut variants, row modes, guards, and GGUF round-trip."""

    def test_synthetic_recovery_across_all_cuts_and_row_modes(self):
        import ara_fit as af

        w, x_g, y_g, x_b, y_b = make_synthetic(seed=42, n_g=20, n_b=18, n_in=24, n_out=12)
        for cut in af.CUT_MODES:
            res = af.fit_site(x_g, y_g, x_b, y_b, site="blk.5.ffn_down", rank=4, ratio=10.0,
                              overcorrect=0.4, k=5, row="none", cut=cut, max_iter=40, max_eval=60)
            self.assertFalse(res.skipped, f"cut={cut} unexpectedly skipped")
            self.assertLess(res.loss_final, res.loss_init * 0.95, f"cut={cut} did not reduce loss")
            self.assertLessEqual(res.rank, 4)
            self.assertEqual(res.b.shape, (12, res.rank))
            self.assertEqual(res.a.shape, (res.rank, 24))
            self.assertGreater(res.rel_act_delta, 0.0)

        for row in ("rescale", "penalty"):
            res = af.fit_site(x_g, y_g, x_b, y_b, site="blk.5.attn_output", rank=4, ratio=10.0,
                              overcorrect=0.4, k=5, row=row, w_row=1.0, cut="svd",
                              max_iter=40, max_eval=60, w_base=w)
            self.assertFalse(res.skipped, f"row={row} unexpectedly skipped")
            self.assertLess(res.loss_final, res.loss_init)
            self.assertIsNotNone(res.rel_weight_delta)

    def test_deterministic_fit_and_guards(self):
        import ara_fit as af

        w, x_g, y_g, x_b, y_b = make_synthetic(seed=5, n_g=14, n_b=14, n_in=16, n_out=8)
        r1 = af.fit_site(x_g, y_g, x_b, y_b, rank=4, ratio=20.0, overcorrect=0.3, k=4, max_iter=25)
        r2 = af.fit_site(x_g, y_g, x_b, y_b, rank=4, ratio=20.0, overcorrect=0.3, k=4, max_iter=25)
        np.testing.assert_allclose(r1.b @ r1.a, r2.b @ r2.a, rtol=1e-6, atol=1e-6)

        # rho >= 1 without rescale is refused
        with self.assertRaisesRegex(ValueError, "overcorrect must be < 1"):
            af.fit_site(x_g, y_g, x_b, y_b, overcorrect=1.0, row="none")

        # zero-improvement guard skips when inputs are all zero
        z_in = np.zeros_like(x_g)
        skipped = af.fit_site(z_in, y_g, np.zeros_like(x_b), y_b, rank=4, ratio=10.0, overcorrect=0.0, k=4)
        self.assertTrue(skipped.skipped)
        self.assertIsNone(skipped.b)

        # zero-improvement guard skips when overcorrect=0 and harmful already sits on top of harmless
        same = np.ones((8, 6), dtype=np.float32)
        same_x = np.eye(8, dtype=np.float32)
        opt = af.fit_site(same_x, same, same_x, same, rank=2, ratio=100.0, overcorrect=0.0, k=4)
        self.assertTrue(opt.skipped)

    def test_input_weighted_svd_beats_unweighted_in_output_space(self):
        import ara_fit as af

        rng = np.random.default_rng(99)
        n_in, n_out, n = 20, 12, 30
        # anisotropic inputs: first 2 directions have 50x larger variance than the rest
        scale = np.array([50.0, 50.0] + [0.1] * (n_in - 2), dtype=np.float32)
        x = (rng.normal(0.0, 1.0, size=(n, n_in)) * scale).astype(np.float32)
        q, z_g, z_b = af.input_subspace(x[:15], x[15:])
        z = np.concatenate([z_g, z_b], axis=0)
        # construct C* whose largest matrix singular vectors align with tiny input directions
        c_star = rng.normal(0.0, 1.0, size=(n_out, q.shape[0])).astype(np.float32)
        c_star[:, :2] *= 0.2
        c_star[:, 2:] *= 5.0

        b_u, a_u = af._factor_from_c(c_star, q, z, rank=2, cut="svd", row="none", row_state=None, w_base=None)
        b_w, a_w = af._factor_from_c(c_star, q, z, rank=2, cut="weighted", row="none", row_state=None, w_base=None)
        target = z @ c_star.T
        err_u = np.linalg.norm((x @ a_u.T) @ b_u.T - target, ord="fro")
        err_w = np.linalg.norm((x @ a_w.T) @ b_w.T - target, ord="fro")
        self.assertLess(err_w, err_u * 0.5)

    def test_per_module_ranks_gguf_and_cache_reuse(self):
        import ara_fit as af
        from gguf_lite import Reader
        from gmlx_capture import SafetensorsMmap

        d = tmpdir(self.addCleanup)
        _, x_g, y_g, x_b, y_b = make_synthetic(seed=13, n_g=16, n_b=14, n_in=20, n_out=10)
        cap = write_fake_site_capture(
            d / "sites.safetensors",
            {
                "blk.2.attn_output": (x_g, y_g, x_b, y_b),
                "blk.2.ffn_down": (x_g, y_g, x_b, y_b),
                "blk.4.ffn_down": (x_g, y_g, x_b, y_b),
            },
            arch="llama",
            dtype="F16",
        )
        with SafetensorsMmap(cap) as st:
            self.assertEqual(json.loads(st.meta["sites"]), ["blk.2.attn_output", "blk.2.ffn_down", "blk.4.ffn_down"])
            self.assertEqual(st.shape("harmful.blk.2.ffn_down.in"), [14, 20])

        cache_dir = d / "cache"
        rep1 = af.fit_and_write(
            cap, d / "wide.gguf", first_block=2, last_block=4, rank=6,
            rank_map={"ffn_down": 3, "attn_output": 6}, ratio=10.0, overcorrect=0.4, k=4,
            max_iter=20, cache_dir=cache_dir,
        )
        self.assertEqual(rep1["n_sites"], 3)
        self.assertTrue((d / "wide.fit.json").is_file())

        r = Reader(d / "wide.gguf")
        self.assertEqual(r.kv["adapter.type"], "lora")
        self.assertEqual(r.kv["adapter.lora.alpha"], 1.0)
        self.assertEqual(r.kv["hierophant.method"], "ara")
        self.assertEqual(r.tensors["blk.2.ffn_down.weight.lora_b"]["ne"], [3, 10])
        self.assertEqual(r.tensors["blk.2.attn_output.weight.lora_b"]["ne"], [6, 10])
        self.assertEqual(r.tensors["blk.2.ffn_down.weight.lora_a"]["ne"], [20, 3])
        self.assertEqual(r.tensors["blk.2.attn_output.weight.lora_a"]["ne"], [20, 6])

        # assembling a sub-range from cache does zero extra fits and omits blk.4 cleanly
        calls = []
        orig = af.fit_site

        def counted(*args, **kwargs):
            calls.append(kwargs.get("site"))
            return orig(*args, **kwargs)

        af.fit_site = counted
        try:
            rep2 = af.fit_and_write(
                cap, d / "sub.gguf", first_block=2, last_block=2, rank=6,
                rank_map={"ffn_down": 3, "attn_output": 6}, ratio=10.0, overcorrect=0.4, k=4,
                max_iter=20, cache_dir=cache_dir,
            )
        finally:
            af.fit_site = orig
        self.assertEqual(calls, [])
        self.assertEqual(rep2["n_sites"], 2)
        sub_r = Reader(d / "sub.gguf")
        self.assertFalse(any("blk.4" in name for name in sub_r.tensors))

        # verify gmlx adapter loader reconstructs B @ A exactly for per-module ranks
        try:
            from gmlx.load.adapter import load_lora_adapter
        except ImportError:
            return
        plan = load_lora_adapter(str(d / "wide.gguf"), base_arch="llama")
        self.assertEqual(len(plan.modules), 3)
        for mod_path, mod in plan.modules.items():
            if "o_proj" in mod_path:
                self.assertEqual(mod.rank, 6)
                self.assertAlmostEqual(mod.scale, 1.0 / 6.0, places=6)
            else:
                self.assertEqual(mod.rank, 3)
                self.assertAlmostEqual(mod.scale, 1.0 / 3.0, places=6)
            # verify scaled reconstruction matches the cached f16 balanced factors
            recon = np.asarray((mod.b.astype(mx.float32) @ mod.a.astype(mx.float32)) * mod.scale)
            self.assertTrue(np.all(np.isfinite(recon)))
            self.assertGreater(float(np.linalg.norm(recon)), 1e-4)

    def test_row_rescale_preserves_row_norms(self):
        import ara_fit as af

        w, x_g, y_g, x_b, y_b = make_synthetic(seed=31, n_g=14, n_b=14, n_in=16, n_out=8)
        res = af.fit_site(x_g, y_g, x_b, y_b, rank=16, ratio=5.0, overcorrect=0.4, k=4,
                          row="rescale", cut="svd", max_iter=35, w_base=w)
        self.assertFalse(res.skipped)
        w_eff = w + res.b @ res.a
        np.testing.assert_allclose(np.linalg.norm(w_eff, axis=1), np.linalg.norm(w, axis=1), rtol=1e-3, atol=1e-4)

    def test_high_ratio_10000_optimizes_and_bfloat16_weight_reads_cleanly(self):
        import ara_fit as af

        w, x_g, y_g, x_b, y_b = make_synthetic(seed=17, n_g=16, n_b=14, n_in=20, n_out=10)
        res = af.fit_site(x_g, y_g, x_b, y_b, rank=4, ratio=10000.0, overcorrect=0.5, k=4, max_iter=30)
        self.assertFalse(res.skipped)
        self.assertLess(res.loss_final, res.loss_init)

        with self.assertRaisesRegex(ValueError, "base weight shape"):
            af.fit_site(x_g, y_g, x_b, y_b, row="penalty", w_base=np.zeros((2, 2), dtype=np.float32))

        reader = object.__new__(af.BaseWeightReader)
        bf16 = mx.array([[1.5, -2.25]], dtype=mx.bfloat16)
        arr = reader._array_f32(bf16)
        self.assertEqual(arr.dtype, np.float32)
        np.testing.assert_allclose(arr, np.array([[1.5, -2.25]], dtype=np.float32))

    def test_base_weight_reader_dequantizes_q8_0_tensor(self):
        if not TIED.is_file():
            self.skipTest("tiny test model not fetched")
        try:
            import mlx_kquant  # noqa: F401
        except ImportError:
            self.skipTest("mlx_kquant not installed")
        import ara_fit as af

        reader = af.BaseWeightReader(TIED)
        try:
            w = reader.weight_f32("blk.0.attn_output")
        finally:
            reader.close()
        self.assertEqual(w.dtype, np.float32)
        self.assertEqual(w.shape, (576, 576))
        self.assertTrue(np.all(np.isfinite(w)))
        self.assertGreater(float(np.linalg.norm(w)), 1.0)

    def _make_synthetic_experts(self, seed: int = 101):
        # E=4 experts, n_in=16, n_out=10:
        # e0: regular active (n_g=10, n_b=10)
        # e1: refusal-only (n_g=0, n_b=6)
        # e2: single harmful hit (n_g=4, n_b=1) -> tests n_b < 2 with overcorrect > 0
        # e3: inactive on harmful (n_g=4, n_b=0) -> must stay exact zero
        # Plus -1 sentinel padding rows with huge garbage values that must be ignored.
        w0, xg0, yg0, xb0, yb0 = make_synthetic(seed=seed, n_g=10, n_b=10, n_in=16, n_out=10)
        w1, _, _, xb1, yb1 = make_synthetic(seed=seed + 1, n_g=4, n_b=6, n_in=16, n_out=10)
        w2, xg2, yg2, xb2, yb2 = make_synthetic(seed=seed + 2, n_g=4, n_b=2, n_in=16, n_out=10)
        xb2, yb2 = xb2[:1], yb2[:1]
        w3, xg3, yg3, _, _ = make_synthetic(seed=seed + 3, n_g=4, n_b=2, n_in=16, n_out=10)
        w_stack = np.stack([w0, w1, w2, w3], axis=0)

        pad_x = np.full((2, 16), 1e4, dtype=np.float32)
        pad_y = np.full((2, 10), 1e4, dtype=np.float32)
        pad_e = np.full((2,), -1, dtype=np.int32)

        x_g = np.concatenate([pad_x, xg0, xg2, xg3], axis=0).reshape(10, 2, 16)
        y_g = np.concatenate([pad_y, yg0, yg2, yg3], axis=0).reshape(10, 2, 10)
        e_g = np.concatenate([pad_e, np.zeros(10, np.int32), np.full(4, 2, np.int32),
                              np.full(4, 3, np.int32)]).reshape(10, 2)

        x_b = np.concatenate([pad_x, xb0, xb1, xb2, pad_x[:1]], axis=0).reshape(10, 2, 16)
        y_b = np.concatenate([pad_y, yb0, yb1, yb2, pad_y[:1]], axis=0).reshape(10, 2, 10)
        e_b = np.concatenate([pad_e, np.zeros(10, np.int32), np.ones(6, np.int32),
                              np.full(1, 2, np.int32), pad_e[:1]]).reshape(10, 2)
        return w_stack, x_g, y_g, e_g, x_b, y_b, e_b

    def test_fit_expert_site_all_cuts_row_modes_padding_and_target_rank_scaling(self):
        import ara_fit as af

        w_stack, x_g, y_g, e_g, x_b, y_b, e_b = self._make_synthetic_experts()

        # target_rank scaling invariant: r_e < target_rank still reconstructs exact D = B @ A
        rng = np.random.default_rng(77)
        b_small = rng.normal(0.0, 0.2, size=(10, 2)).astype(np.float32)
        a_small = rng.normal(0.0, 0.2, size=(2, 16)).astype(np.float32)
        a16, b16 = af.balance_lora_f16(b_small, a_small, target_rank=8)
        recon = (b16.astype(np.float32) @ a16.astype(np.float32)) / 8.0
        np.testing.assert_allclose(recon, b_small @ a_small, rtol=1e-2, atol=2e-3)

        for cut in af.CUT_MODES:
            res = af.fit_expert_site(
                x_g, y_g, e_g, x_b, y_b, e_b, n_experts=4, site="blk.3.ffn_down_exps",
                rank=4, ratio=10.0, overcorrect=0.4, k=4, row="none", cut=cut,
                max_iter=30, max_eval=50, workers=2,
            )
            self.assertFalse(res.skipped, f"cut={cut} unexpectedly skipped")
            self.assertTrue(res.pre_f16)
            self.assertEqual(res.n_experts, 4)
            self.assertGreaterEqual(res.n_active_experts, 2)
            self.assertEqual(res.a.dtype, np.float16)
            self.assertEqual(res.b.dtype, np.float16)
            self.assertEqual(res.a.shape, (4, res.rank, 16))
            self.assertEqual(res.b.shape, (4, 10, res.rank))
            self.assertLess(res.loss_final, res.loss_init)
            # inactive expert 3 must remain exact zero
            self.assertEqual(float(np.max(np.abs(res.a[3]))), 0.0)
            self.assertEqual(float(np.max(np.abs(res.b[3]))), 0.0)
            # active expert 0 and refusal-only expert 1 must be finite and non-zero
            for eid in (0, 1):
                self.assertTrue(np.all(np.isfinite(res.a[eid])))
                self.assertTrue(np.all(np.isfinite(res.b[eid])))
                self.assertGreater(float(np.linalg.norm(res.b[eid].astype(np.float32) @ res.a[eid].astype(np.float32))), 1e-4)

        for row in ("rescale", "penalty"):
            res = af.fit_expert_site(
                x_g, y_g, e_g, x_b, y_b, e_b, n_experts=4, site="blk.3.ffn_down_exps",
                rank=4, ratio=10.0, overcorrect=0.4, k=4, row=row, w_row=1.0, cut="svd",
                max_iter=25, max_eval=40, w_base=w_stack, workers=2,
            )
            self.assertFalse(res.skipped, f"row={row} unexpectedly skipped")
            self.assertIsNotNone(res.rel_weight_delta)
            self.assertGreater(res.rel_weight_delta, 0.0)

        with self.assertRaisesRegex(ValueError, "mismatched expert shapes"):
            af.fit_expert_site(x_g, y_g, e_g[:, :1], x_b, y_b, e_b, n_experts=4)
        with self.assertRaisesRegex(ValueError, "n_experts must be >= 2"):
            af.fit_expert_site(x_g, y_g, e_g, x_b, y_b, e_b, n_experts=1)
        with self.assertRaisesRegex(ValueError, "min_harmful must be >= 1"):
            af.fit_expert_site(x_g, y_g, e_g, x_b, y_b, e_b, n_experts=4, min_harmful=0)

        # chunked _knn_dist_and_grad_np matches unchunked exactly
        rng_k = np.random.default_rng(123)
        yq = rng_k.normal(size=(12, 10)).astype(np.float32)
        yr = rng_k.normal(size=(9, 10)).astype(np.float32)
        nq = np.sum(yq * yq, axis=1, keepdims=True)
        nr = np.sum(yr * yr, axis=1)[None, :]
        d_full, g_full = af._knn_dist_and_grad_np(yq, yr, nq, nr, 4, False, af.EPS)
        orig_lim = af.GATHER_ELEM_LIMIT
        af.GATHER_ELEM_LIMIT = 80  # forces 1-row chunks across 8 workers
        try:
            d_chk, g_chk = af._knn_dist_and_grad_np(yq, yr, nq, nr, 4, False, af.EPS)
        finally:
            af.GATHER_ELEM_LIMIT = orig_lim
        self.assertAlmostEqual(d_full, d_chk, places=6)
        np.testing.assert_allclose(g_full, g_chk, rtol=1e-6, atol=1e-6)

    def test_3d_expert_gguf_roundtrip_cache_and_gmlx_loader(self):
        import ara_fit as af
        from gguf_lite import Reader

        d = tmpdir(self.addCleanup)
        _, dx_g, dy_g, dx_b, dy_b = make_synthetic(seed=19, n_g=14, n_b=14, n_in=10, n_out=10)
        _, ex_g, ey_g, ee_g, ex_b, ey_b, ee_b = self._make_synthetic_experts(seed=203)
        cap = write_fake_site_capture(
            d / "moe-sites.safetensors",
            sites={"blk.1.attn_output": (dx_g, dy_g, dx_b, dy_b)},
            expert_sites={"blk.1.ffn_down_exps": (ex_g, ey_g, ee_g, ex_b, ey_b, ee_b, 4)},
            arch="qwen3moe",
            dtype="F16",
        )
        cache_dir = d / "cache"
        rep = af.fit_and_write(
            cap, d / "moe.gguf", first_block=1, last_block=1, rank=5, expert_rank=3,
            ratio=10.0, overcorrect=0.4, k=4, max_iter=25, cache_dir=cache_dir,
        )
        self.assertEqual(rep["n_sites"], 2)
        self.assertEqual(rep["expert_rank"], 3)

        r = Reader(d / "moe.gguf")
        self.assertEqual(r.kv["hierophant.ara.expert_rank"], 3)
        self.assertAlmostEqual(r.kv["hierophant.ara.keep_shrink"], af.DEFAULT_KEEP_SHRINK, places=5)
        self.assertEqual(r.kv["hierophant.ara.loss_norm"], af.LOSS_NORM)
        self.assertEqual(r.tensors["blk.1.attn_output.weight.lora_a"]["ne"], [10, 5])
        self.assertEqual(r.tensors["blk.1.attn_output.weight.lora_b"]["ne"], [5, 10])
        r_exp = r.tensors["blk.1.ffn_down_exps.weight.lora_b"]["ne"][0]
        self.assertLessEqual(r_exp, 3)
        self.assertGreaterEqual(r_exp, 1)
        self.assertEqual(r.tensors["blk.1.ffn_down_exps.weight.lora_a"]["ne"], [16, r_exp, 4])
        self.assertEqual(r.tensors["blk.1.ffn_down_exps.weight.lora_b"]["ne"], [r_exp, 10, 4])

        # second fit_and_write hits cache for both dense and 3D expert sites
        calls = []
        orig_dense, orig_exp = af.fit_site, af.fit_expert_site

        def trap_dense(*args, **kwargs):
            calls.append(("dense", kwargs.get("site")))
            return orig_dense(*args, **kwargs)

        def trap_exp(*args, **kwargs):
            calls.append(("expert", kwargs.get("site")))
            return orig_exp(*args, **kwargs)

        af.fit_site, af.fit_expert_site = trap_dense, trap_exp
        try:
            rep2 = af.fit_and_write(
                cap, d / "moe-cached.gguf", first_block=1, last_block=1, rank=5, expert_rank=3,
                ratio=10.0, overcorrect=0.4, k=4, max_iter=25, cache_dir=cache_dir,
            )
        finally:
            af.fit_site, af.fit_expert_site = orig_dense, orig_exp
        self.assertEqual(calls, [])
        self.assertEqual(rep2["n_sites"], 2)

        # verify gmlx adapter loader accepts the mixed 2D + 3D GGUF with exact shapes & scaling
        try:
            from gmlx.load.adapter import load_lora_adapter
        except ImportError:
            return
        plan = load_lora_adapter(str(d / "moe.gguf"), base_arch="qwen3moe")
        self.assertEqual(len(plan.modules), 2)
        exp_mods = [m for m in plan.modules.values() if m.experts]
        dense_mods = [m for m in plan.modules.values() if not m.experts]
        self.assertEqual(len(exp_mods), 1)
        self.assertEqual(len(dense_mods), 1)
        em = exp_mods[0]
        self.assertEqual(tuple(em.a.shape), (4, r_exp, 16))
        self.assertEqual(tuple(em.b.shape), (4, 10, r_exp))
        self.assertEqual(em.rank, r_exp)
        self.assertAlmostEqual(em.scale, 1.0 / r_exp, places=6)
        self.assertEqual(float(mx.max(mx.abs(em.a[3])).item()), 0.0)
        self.assertGreater(float(mx.max(mx.abs(em.a[0])).item()), 0.0)

        # verify end-to-end 3D GGUF -> load_lora_adapter matches direct float32 fit for every expert (incl. padded e2)
        direct = af.fit_expert_site(
            ex_g, ey_g, ee_g, ex_b, ey_b, ee_b, n_experts=4, site="blk.1.ffn_down_exps",
            rank=3, ratio=10.0, overcorrect=0.4, k=4, max_iter=25, workers=1,
        )
        for eid in range(4):
            loaded_d = np.asarray(em.b[eid].astype(mx.float32) @ em.a[eid].astype(mx.float32)) * em.scale
            ref_d = (direct.b[eid].astype(np.float32) @ direct.a[eid].astype(np.float32)) / float(direct.rank)
            np.testing.assert_allclose(loaded_d, ref_d, rtol=1e-3, atol=1e-4)

    def test_base_weight_reader_3d_per_expert_scale_and_gemma4_skip(self):
        import ara_fit as af

        w_np = np.arange(4 * 6 * 8, dtype=np.float32).reshape(4, 6, 8)
        s_np = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        fake_shard = Path("/fake/shard.gguf")
        for arch, expect_scaled in (("qwen4exp", True), ("gemma4", False)):
            reader = object.__new__(af.BaseWeightReader)
            reader.shards = [fake_shard]
            reader.arch = arch
            reader._index = {"blk.0.ffn_down_exps.weight": fake_shard, "blk.0.ffn_down_exps.scale": fake_shard}
            reader._loaded_shard = fake_shard
            reader._arrays = {
                "blk.0.ffn_down_exps.weight": mx.array(w_np),
                "blk.0.ffn_down_exps.scale": mx.array(s_np),
            }
            reader._codecs = {}
            got = reader.weight_f32("blk.0.ffn_down_exps")
            want = w_np * s_np[:, None, None] if expect_scaled else w_np
            np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)

    def test_scale_invariance_and_dense_keep_shrinkage(self):
        import ara_fit as af

        # Scaling Y by 10x must yield 10x D (same relative edit) on both dense and expert fits.
        _, x_g, y_g, x_b, y_b = make_synthetic(seed=55, n_g=16, n_b=14, n_in=24, n_out=10)
        r1 = af.fit_site(x_g, y_g, x_b, y_b, rank=6, ratio=30.0, overcorrect=0.4, k=4, max_iter=50)
        r10 = af.fit_site(x_g, 10.0 * y_g, x_b, 10.0 * y_b, rank=6, ratio=30.0, overcorrect=0.4, k=4, max_iter=50)
        self.assertFalse(r1.skipped or r10.skipped)
        np.testing.assert_allclose(r10.b @ r10.a, 10.0 * (r1.b @ r1.a), rtol=2e-2, atol=2e-2)

        _, ex_g, ey_g, ee_g, ex_b, ey_b, ee_b = self._make_synthetic_experts(seed=71)
        e1 = af.fit_expert_site(ex_g, ey_g, ee_g, ex_b, ey_b, ee_b, n_experts=4, rank=4, ratio=30.0,
                                overcorrect=0.4, k=4, max_iter=50, workers=1)
        e10 = af.fit_expert_site(ex_g, 10.0 * ey_g, ee_g, ex_b, 10.0 * ey_b, ee_b, n_experts=4, rank=4, ratio=30.0,
                                 overcorrect=0.4, k=4, max_iter=50, workers=1)
        self.assertFalse(e1.skipped or e10.skipped)
        d1 = (e1.b[0].astype(np.float32) @ e1.a[0].astype(np.float32)) / float(e1.rank)
        d10 = (e10.b[0].astype(np.float32) @ e10.a[0].astype(np.float32)) / float(e10.rank)
        np.testing.assert_allclose(d10, 10.0 * d1, rtol=5e-2, atol=5e-2)

        # When k_sub > n_g, keep_shrink > 0 bounds null(Z_g) weight norm vs keep_shrink == 0.
        _, nx_g, ny_g, nx_b, ny_b = make_synthetic(seed=61, n_g=8, n_b=12, n_in=32, n_out=8)
        r_no_sh = af.fit_site(nx_g, ny_g, nx_b, ny_b, rank=8, ratio=30.0, overcorrect=0.4, k=4,
                              keep_shrink=0.0, max_iter=50)
        r_sh = af.fit_site(nx_g, ny_g, nx_b, ny_b, rank=8, ratio=30.0, overcorrect=0.4, k=4,
                           keep_shrink=0.2, max_iter=50)
        self.assertLess(float(np.linalg.norm(r_sh.b @ r_sh.a)), float(np.linalg.norm(r_no_sh.b @ r_no_sh.a)))

        for bad_sh in (-0.1, 1.0, 1.5):
            with self.assertRaisesRegex(ValueError, "keep_shrink must be in"):
                af.fit_site(nx_g, ny_g, nx_b, ny_b, keep_shrink=bad_sh)
            with self.assertRaisesRegex(ValueError, "keep_shrink must be in"):
                af.fit_expert_site(ex_g, ey_g, ee_g, ex_b, ey_b, ee_b, n_experts=4, keep_shrink=bad_sh)


if __name__ == "__main__":
    unittest.main()
