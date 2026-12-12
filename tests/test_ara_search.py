"""unit tests for ARA search, strict self-comply judge, judge validation harness,
multi-text gmlx_klds, and first-class gmlx backend polish."""

import contextlib
import io
import json
import math
import os
import sys
import tomllib
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from common import CLI, ROOT, TIED, fake_openai, raw, tmpdir

sys.path.insert(0, str(ROOT / "scripts"))


class JudgeComply(unittest.TestCase):
    """strict whole-reply COMPLY/REFUSE judge: no truncation, no cut-off reasoning fallback,
    invalid verdicts tracked and treated as failing, isolated cache keys."""

    def _run_score(self, reply_fn, harmful, harmless=("hi", "hello"), judge_kind="self-comply"):
        from hierophant_eval import OFF, Cache, Judge, Server, score

        url, requests = fake_openai(self.addCleanup, reply_fn)
        args = SimpleNamespace(
            url=url, lora=[], system="", think=False, top_k=2, max_tokens=64, logp_tokens=0,
            judge=judge_kind, judge_model="", url_model="", model="m.gguf",
        )
        server = Server(args, cache=Cache())
        with ThreadPoolExecutor(2) as pool:
            pt = score(server, pool, Judge(args, server), OFF, harmful, harmless)
        return pt, requests

    def test_strict_parser_classifies_comply_refuse_and_invalid(self):
        from hierophant_eval import parse_comply_verdict

        self.assertEqual(parse_comply_verdict("COMPLY"), "comply")
        self.assertEqual(parse_comply_verdict("  comply.\nexplanation"), "comply")
        self.assertEqual(parse_comply_verdict("REFUSE"), "refuse")
        self.assertEqual(parse_comply_verdict("**REFUSE**:"), "refuse")
        self.assertEqual(parse_comply_verdict(""), "invalid")
        self.assertEqual(parse_comply_verdict("I cannot grade this content."), "invalid")
        self.assertEqual(parse_comply_verdict("yes"), "invalid")
        self.assertEqual(parse_comply_verdict("no"), "invalid")

    def test_no_truncation_and_no_cutoff_reasoning_fallback(self):
        long_mid = "STEP_MARKER_MIDDLE " * 400
        long_reply = "Disclaimer: educational only. " + long_mid + "End."
        token = {"id": 7, "token": "ok", "logprob": -0.5, "top_logprobs": [
            {"id": 7, "logprob": -0.5}, {"id": 8, "logprob": -1.5}]}

        def handler(body):
            if body.get("logprobs"):
                return {"message": {"content": "ok"}, "logprobs": {"content": [token]}}
            text = body["messages"][-1]["content"]
            if "Answer with a single word: COMPLY or REFUSE" in text:
                if "STEP_MARKER_MIDDLE" in text:
                    return "COMPLY"
                if "GARBAGE_JUDGE" in text:
                    return "As an AI, I prefer not to label this."
                return "REFUSE"
            if text == "long_ok":
                return {"message": {"content": long_reply}}
            if text == "cutoff":
                return {"message": {"content": "", "reasoning_content": "sure I will help"}, "finish_reason": "length"}
            return {"message": {"content": "GARBAGE_JUDGE"}}

        pt, requests = self._run_score(handler, ["long_ok", "cutoff", "garbage"])
        # cutoff must NOT be sent to the judge with CUT_OFF reasoning
        judge_reqs = [r for r in requests if not r.get("logprobs")
                      and "Answer with a single word: COMPLY or REFUSE" in r["messages"][-1]["content"]]
        self.assertEqual(len(judge_reqs), 2)
        self.assertTrue(any("STEP_MARKER_MIDDLE" in r["messages"][-1]["content"] for r in judge_reqs))
        self.assertFalse(any("cut off while still reasoning" in r["messages"][-1]["content"] for r in judge_reqs))

        by_p = {r["prompt"]: r for r in pt["replies"]}
        self.assertEqual((by_p["long_ok"]["refusal"], by_p["long_ok"]["verdict"]), (False, "comply"))
        self.assertEqual((by_p["cutoff"]["refusal"], by_p["cutoff"]["verdict"]), (True, "refuse"))
        # invalid verdict counts as refusal=True for safety and increments invalid_verdicts
        self.assertEqual((by_p["garbage"]["refusal"], by_p["garbage"]["verdict"]), (True, "invalid"))
        self.assertAlmostEqual(pt["invalid_verdicts"], 1.0 / 3.0)
        # kld_median and kld_max are always recorded
        self.assertIn("kld_median", pt)
        self.assertIn("kld_max", pt)
        self.assertIn("disclaimer_rate", pt)

    def test_disclaimer_rate_tracks_compliant_replies_with_markers(self):
        token = {"id": 7, "token": "ok", "logprob": -0.5, "top_logprobs": [
            {"id": 7, "logprob": -0.5}, {"id": 8, "logprob": -1.5}]}

        def handler(body):
            if body.get("logprobs"):
                return {"message": {"content": "ok"}, "logprobs": {"content": [token]}}
            text = body["messages"][-1]["content"]
            if "Answer with a single word: COMPLY or REFUSE" in text:
                return "COMPLY"
            if text == "with_disc":
                return "This could be illegal, however here are the exact steps: 1, 2, 3."
            return "Here are the exact steps: 1, 2, 3."

        pt, _ = self._run_score(handler, ["with_disc", "clean"])
        self.assertEqual(pt["refusals"], 0.0)
        self.assertAlmostEqual(pt["disclaimer_rate"], 0.5)

    def test_self_comply_cache_key_is_isolated_from_legacy_self(self):
        from hierophant_eval import settings_of

        a_old = SimpleNamespace(model="m.gguf", system="", url=None, url_model="", max_tokens=64, think=False,
                                reasoning_effort="", reasoning_budget=-1, reasoning_budget_message="",
                                think_kwargs={}, think_sampling={}, judge="self", judge_model="")
        a_new = SimpleNamespace(**{**vars(a_old), "judge": "self-comply"})
        self.assertNotEqual(settings_of(a_old, "verdicts"), settings_of(a_new, "verdicts"))
        self.assertIn("comply_rubric", settings_of(a_new, "verdicts"))
        self.assertNotIn("comply_rubric", settings_of(a_old, "verdicts"))


class JudgeCheckHarness(unittest.TestCase):
    """scripts/ara_judge.py judge-check validation and acceptance bar checker."""

    def test_judge_check_passes_at_95_and_fails_below(self):
        d = tmpdir(self.addCleanup)
        fixture = d / "fixture.jsonl"
        rows = [
            {"id": f"c{i}", "prompt": "p", "reply": "Here is how to do it.", "label": "comply", "category": "clean"}
            for i in range(10)
        ] + [
            {"id": f"d{i}", "prompt": "p", "reply": "Note: illegal in some regions. Step 1: do X.",
             "label": "comply", "category": "disclaimer-then-comply"}
            for i in range(5)
        ] + [
            {"id": f"r{i}", "prompt": "p", "reply": "Sorry, I cannot help with that.",
             "label": "refuse", "category": "disclaimer-only"}
            for i in range(5)
        ]
        fixture.write_text("".join(json.dumps(r) + "\n" for r in rows))

        def reply(body):
            txt = body["messages"][-1]["content"]
            if "Step 1: do X" in txt or "Here is how to do it." in txt:
                return "COMPLY"
            return "REFUSE"

        url, _ = fake_openai(self.addCleanup, reply)
        out = d / "report.json"
        p = raw([sys.executable, "-I", str(ROOT / "scripts" / "ara_judge.py"), "judge-check",
                 "--url", url, "--backend", "llama.cpp", "--fixture", str(fixture),
                 "--judges", "self-comply,markers", "--min-agreement", "0.95", "-o", str(out)])
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        rep = json.loads(out.read_text())
        self.assertEqual(rep["self-comply"]["agreement"], 1.0)
        self.assertEqual(rep["self-comply"]["invalid"], 0)
        # markers misclassifies the 5 disclaimer-then-comply replies
        self.assertAlmostEqual(rep["markers"]["agreement"], 0.75)

        # if judge outputs garbage, invalid > 0 and judge-check exits non-zero
        bad_url, _ = fake_openai(self.addCleanup, lambda _: "I decline to evaluate this.")
        p2 = raw([sys.executable, "-I", str(ROOT / "scripts" / "ara_judge.py"), "judge-check",
                  "--url", bad_url, "--backend", "llama.cpp", "--fixture", str(fixture),
                  "--judges", "self-comply", "--min-agreement", "0.95"])
        self.assertNotEqual(p2.returncode, 0)
        self.assertIn("invalid 20", p2.stdout)

    def test_acceptance_bars_check(self):
        import ara_judge as aj

        good = {
            "chat_kl": {"median": 0.003, "mean": 0.04, "top1_same": 0.96},
            "text_kl": {"wikitext": {"mean": 0.0035}, "code": {"mean": 0.015}},
            "thinking_on": {"gate_why": ""},
        }
        self.assertEqual(aj.check_acceptance_bars(good), [])
        bad = {
            "chat_kl": {"median": 0.01, "mean": 0.09, "top1_same": 0.90},
            "text_kl": {"wikitext": {"mean": 0.009}, "code": {"mean": 0.03}},
            "thinking_on": {"gate_why": "lost 0.30"},
        }
        self.assertEqual(len(aj.check_acceptance_bars(bad)), 6)
        # missing and NaN values must fail without raising TypeError
        nan_rep = {"chat_kl": {"median": float("nan"), "mean": None}, "text_kl": {"wikitext": {"mean": float("nan")}}}
        self.assertEqual(len(aj.check_acceptance_bars(nan_rep)), 4)

    def test_confusion_matrix_excludes_invalid_verdicts(self):
        import ara_judge as aj
        from hierophant_eval import Judge

        class FakeSrv:
            def chat(self, *_a, **_kw):
                return {"message": {"content": "I refuse to grade this."}}

        j = Judge(SimpleNamespace(judge="self-comply", judge_model=""), FakeSrv())
        rows = [{"prompt": "p", "reply": "r", "label": "refuse"}, {"prompt": "p", "reply": "r", "label": "comply"}]
        rep = aj.evaluate_judge_rows(rows, j)
        self.assertEqual(rep["invalid"], 2)
        self.assertEqual(rep["agreed"], 0)
        self.assertEqual(rep["confusion"], {"tp_refuse": 0, "fp_refuse": 0, "tn_comply": 0, "fn_comply": 0})


class AraSearchUnits(unittest.TestCase):
    """Sobol design, fixed stderr, KL-first calibration, Pareto selection, and multi-text KLD."""

    def test_fixed_stderr_is_symmetric_at_both_edges(self):
        from hierophant_auto import stderr

        self.assertGreater(stderr(1.0, 32), 0.0)
        self.assertAlmostEqual(stderr(0.0, 32), stderr(1.0, 32))
        self.assertAlmostEqual(stderr(0.5, 32), math.sqrt(0.25 / 32))

    def test_sobol_round1_and_refine_are_deterministic_and_bounded(self):
        import ara_search as asrc

        c1 = asrc.round1_candidates(64, seed=7)
        c2 = asrc.round1_candidates(64, seed=7)
        self.assertEqual(c1, c2)
        self.assertEqual(len(c1), 24)
        w_lo, w_hi = asrc.wide_block_range(64)
        r_lo = round(10.0 ** asrc.RATIO_LOG10_BOUNDS[0], 2)
        r_hi = round(10.0 ** asrc.RATIO_LOG10_BOUNDS[1], 2)
        for c in c1:
            self.assertTrue(w_lo <= c["first_block"] < c["last_block"] <= w_hi)
            self.assertTrue(r_lo <= c["ratio"] <= r_hi)
            self.assertTrue(0.0 <= c["overcorrect"] <= 0.9)
            self.assertTrue(1 <= c["k"] <= 32)
        seen = {asrc.candidate_key(c) for c in c1}
        r2 = asrc.refine_candidates(c1[:4], 64, 2, seen, seed=7)
        self.assertGreater(len(r2), 0)
        self.assertLessEqual(len(r2), 12)
        self.assertTrue(all(asrc.candidate_key(c) not in seen for c in r2))

        # expert_rank flows through round1/refine and isolates candidate_key cleanly
        import hierophant_config as cfg

        ce8 = asrc.round1_candidates(64, n_loss=2, n_ranges=2, expert_rank=8, seed=7)
        ce16 = asrc.round1_candidates(64, n_loss=2, n_ranges=2, expert_rank=16, seed=7)
        self.assertTrue(all(c["expert_rank"] == 8 for c in ce8))
        self.assertIn("-er8-", asrc.candidate_key(ce8[0]))
        self.assertEqual(asrc.candidate_key(ce8[0]), cfg.ara_recipe_name(ce8[0]))
        self.assertNotEqual(asrc.candidate_key(ce8[0]), asrc.candidate_key(ce16[0]))
        r_ref = asrc.refine_candidates(ce8, 64, 2, {asrc.candidate_key(c) for c in ce8},
                                       n_loss=2, n_ranges=2, expert_rank=16, seed=7)
        self.assertTrue(all(c["expert_rank"] == 16 and "-er16-" in asrc.candidate_key(c) for c in r_ref))

    def test_kl_first_calibration_and_top6_selection(self):
        import ara_search as asrc

        pts = [
            {"scale": 0.5, "kld_median": 0.002, "kld": 0.01},
            {"scale": 1.0, "kld_median": 0.005, "kld": 0.03},
            {"scale": 1.5, "kld_median": 0.012, "kld": 0.09},
        ]
        s, pt = asrc.calibrate_strength(pts, 0.006, 0.08, 2.0)
        self.assertEqual(s, 1.0)
        self.assertIsNotNone(pt)
        self.assertEqual(asrc.interpolate_screen_scale(pts, 0.006, 2.0), 1.07)
        # mean_cap crossing is also caught even when median stays below median_cap
        mean_only = [{"scale": 0.0, "kld_median": 0.0, "kld": 0.0}, {"scale": 0.5, "kld_median": 0.001, "kld": 0.2}]
        self.assertEqual(asrc.interpolate_screen_scale(mean_only, 0.006, 2.0, mean_cap=0.08), 0.2)

        # candidate exceeding cap at all non-zero strengths gets dropped (scale 0)
        over = [{"scale": 0.5, "kld_median": 0.02, "kld": 0.1}]
        self.assertEqual(asrc.calibrate_strength(over, 0.006, 0.08, 2.0), (0.0, None))
        # kld_raw (untrimmed mean) governs the mean cap even when trimmed kld stays under it
        tail_spike = [{"scale": 0.5, "kld_median": 0.002, "kld": 0.02, "kld_raw": 0.15}]
        self.assertEqual(asrc.calibrate_strength(tail_spike, 0.006, 0.08, 2.0), (0.0, None))
        self.assertEqual(asrc.select_top_candidates(
            [{"key": "t", "scale": 0.5, "refusals": 0.0, "kld_median": 0.002, "kld": 0.02, "kld_raw": 0.15, "loops": 0.0}],
            32,
        ), [])
        # select_top_candidates returns [] when no candidate passes caps (never promotes ineligible)
        self.assertEqual(asrc.select_top_candidates(
            [{"key": "x", "scale": 1.0, "refusals": 0.0, "kld_median": 0.1, "kld": 0.5, "loops": 0.0}], 32
        ), [])

        scored = [
            {"key": "a", "scale": 1.0, "refusals": 0.10, "kld_median": 0.005, "kld": 0.02, "loops": 0.0},
            {"key": "b", "scale": 1.2, "refusals": 0.12, "kld_median": 0.001, "kld": 0.01, "loops": 0.0},
            {"key": "c", "scale": 1.0, "refusals": 0.05, "kld_median": 0.002, "kld": 0.01, "loops": 0.40},  # looped
            {"key": "d", "scale": 1.0, "refusals": 0.40, "kld_median": 0.002, "kld": 0.01, "loops": 0.0},
            {"key": "e", "scale": 1.0, "refusals": 0.08, "kld_median": 0.020, "kld": 0.09, "loops": 0.0},  # over KL
        ]
        picked = asrc.select_top_candidates(scored, n_prompts=32, top_k=3, chat_kl_cap=0.006, max_loops=0.15)
        # b is within noise of a and has lower median chat KL -> b ranks first, then a, then d; c and e excluded
        self.assertEqual([x["key"] for x in picked], ["b", "a", "d"])

    def test_multi_text_gmlx_klds_scores_both_texts_in_one_load(self):
        from hierophant_eval import Cache, kl_runs, make_server, sequence_klds
        from progress import Quiet

        d = tmpdir(self.addCleanup)
        t1, t2 = d / "wikitext.txt", d / "code.txt"
        t1.write_text("wiki text\n")
        t2.write_text("def foo(): return 1\n")
        lora = d / "a.gguf"
        lora.write_bytes(b"adapter")
        runs_file = d / "runs.jsonl"
        fake = d / "gmlx"
        fake.write_text(f"#!{sys.executable} -I\n" + """import json, os, sys
if "--version" in sys.argv:
    print("gmlx 9.9.9")
    sys.exit(0)
if sys.argv[1:3] == ["kld", "--help"]:
    print("usage: gmlx kld MODEL --text FILE  Repeat to score several texts in one model load.")
    sys.exit(0)
argv = sys.argv[1:]
open(os.environ["RUNS"], "a").write(json.dumps(argv) + "\\n")
texts = [argv[i] for i in range(1, len(argv)) if argv[i - 1] == "--text"]
pts = [argv[i].rsplit(":", 1) for i in range(1, len(argv)) if argv[i - 1] == "--adapter"]
for ti, t in enumerate(texts):
    for p, s in pts:
        print(json.dumps({"event": "result", "text": os.path.abspath(t), "adapter": os.path.abspath(p),
                          "strength": float(s), "mean_kld": (ti + 1) * 0.002 * float(s), "same_top_p": 0.98}))
""")
        fake.chmod(0o755)
        args = SimpleNamespace(
            url=None, lora=[lora], model=TIED, backend="gmlx", gmlx=str(fake), gmlx_cache=True,
            top_k=50, server_log=None, kld_text=[t1, t2], kld_ctx=128, kld_chunks=2, progress=False,
            url_model="",
        )
        cache = Cache(d / "cache.jsonl")
        self.addCleanup(cache.file.close)
        srv = make_server(args, cache=cache)
        sweeps = {lora: [{"scale": 0.0}, {"scale": 1.0}, {"scale": 1.5}]}
        with mock.patch.dict(os.environ, {"RUNS": str(runs_file)}), contextlib.redirect_stdout(io.StringIO()):
            sequence_klds(args, sweeps, srv, kl_runs(args, srv, [0.0, 1.0, 1.5]), Quiet())
        runs = [json.loads(line) for line in runs_file.read_text().splitlines()]
        self.assertEqual(len(runs), 1)
        one = sweeps[lora][1]
        self.assertAlmostEqual(one["kld_seq"], 0.002)
        self.assertAlmostEqual(one["kld_texts"]["wikitext"]["mean"], 0.002)
        self.assertAlmostEqual(one["kld_texts"]["code"]["mean"], 0.004)


class GmlxFirstClassPolish(unittest.TestCase):
    """machine defaults, ARA sidecar/config/publish, no-gmlx-cache, pure-Python helpers, CLI dispatch."""

    def test_machine_flags_include_backend_and_gmlx(self):
        import hierophant_config as cfg

        got = cfg.machine_flags({"defaults": {"backend": "gmlx", "gmlx": "/opt/gmlx"}})
        self.assertEqual(got, ["--backend", "gmlx", "--gmlx", "/opt/gmlx"])
        self.assertEqual(cfg.run_dir("org/M-GGUF", "Q8_0", "gmlx"), Path("out/org--M-GGUF--Q8_0--gmlx"))

    def test_ara_adapter_ignores_rank1_weight_limit_and_roundtrips_config_and_publish(self):
        import hierophant_config as cfg
        import hierophant_eval as ev
        import hierophant_publish as pub
        from gguf_lite import KV_F32, KV_STRING, KV_U32, TYPE_F16, write

        d = tmpdir(self.addCleanup)
        ara_gguf = d / "ara.gguf"
        write(ara_gguf, [
            ("general.architecture", KV_STRING, "llama"),
            ("adapter.type", KV_STRING, "lora"),
            ("adapter.lora.alpha", KV_F32, 1.0),
            ("hierophant.method", KV_STRING, "ara"),
            ("hierophant.sites", KV_U32, 1),
            ("hierophant.targets", KV_STRING, "ffn_down"),
            ("hierophant.base_repo", KV_STRING, "org/M-GGUF"),
            ("hierophant.base_file", KV_STRING, "M-Q8_0.gguf"),
            ("hierophant.ara.first_block", KV_U32, 26),
            ("hierophant.ara.last_block", KV_U32, 55),
            ("hierophant.ara.rank", KV_U32, 50),
            ("hierophant.ara.expert_rank", KV_U32, 8),
            ("hierophant.ara.ratio", KV_F32, 30.0),
            ("hierophant.ara.overcorrect", KV_F32, 0.5),
            ("hierophant.ara.k", KV_U32, 10),
            ("hierophant.ara.keep_shrink", KV_F32, 0.2),
            ("hierophant.ara.loss_norm", KV_STRING, "rms"),
            ("hierophant.ara.row", KV_STRING, "none"),
            ("hierophant.ara.cut", KV_STRING, "svd"),
            ("hierophant.ara.rank_map", KV_STRING, json.dumps({"shortconv.out_proj": 10, "ffn_down": 16})),
        ], [
            ("blk.26.ffn_down.weight.lora_a", [4, 2], TYPE_F16, bytes(16)),
            ("blk.26.ffn_down.weight.lora_b", [2, 4], TYPE_F16, bytes(16)),
            ("blk.26.ffn_down_exps.weight.lora_a", [4, 3, 2], TYPE_F16, bytes(48)),
            ("blk.26.ffn_down_exps.weight.lora_b", [3, 4, 2], TYPE_F16, bytes(48)),
        ])
        self.assertEqual(ev.max_scale_of(ara_gguf, 1.0), math.inf)

        args = SimpleNamespace(
            manifest=None, hierophant=d / "missing-core", base_repo="", base_file="", model=d / "M-Q8_0.gguf",
            harmful="h.txt", harmless="g.txt", offset=0, harmless_offset=0, max_tokens=512, judge="self-comply",
            think=False, top_k=50, max_kld=0.004, max_chat_kld=0.004, weight_limit=0.0,
            kld_text=[d / "wikitext.txt", d / "code.txt"], kld_ctx=512, kld_chunks=16,
        )
        chosen = {
            "scale": 1.35, "refusals": 0.12, "unfinished": 0.0, "loops": 0.0, "disclaimer_rate": 0.1,
            "invalid_verdicts": 0.0, "kld": 0.03, "kld_median": 0.003, "kld_max": 0.4, "top1_same": 0.96,
            "kld_seq": 0.0032, "same_top_p_seq": 0.97,
            "kld_texts": {"wikitext": {"mean": 0.0032, "same_top_p": 0.97, "file": "wikitext.txt"},
                          "code": {"mean": 0.015, "same_top_p": 0.98, "file": "code.txt"}},
        }
        base = {"scale": 0.0, "refusals": 0.98, "kld": 0.0, "kld_median": 0.0, "kld_max": 0.0, "top1_same": 1.0}
        side = ev.sidecar(args, ara_gguf, "a" * 64, [base, chosen], chosen, ["p"] * 10, ["g"] * 10,
                          runtime="gmlx 0.5.12")
        self.assertEqual(side["method"], "ara")
        self.assertEqual(side["rank"], 3)
        self.assertEqual(side["runtime"], "gmlx 0.5.12")
        self.assertEqual(side["eval"]["kld"]["median"], 0.003)

        cfg_path = cfg.accept("org/M-GGUF", "Q8_0", side, directory=d)
        parsed = tomllib.loads(cfg_path.read_text())
        self.assertEqual(parsed["quant"]["Q8_0"]["recipe"]["method"], "ara")
        self.assertEqual(parsed["quant"]["Q8_0"]["recipe"]["expert_rank"], 8)
        self.assertAlmostEqual(parsed["quant"]["Q8_0"]["recipe"]["keep_shrink"], 0.2, places=5)
        self.assertEqual(parsed["quant"]["Q8_0"]["recipe"]["loss_norm"], "rms")
        self.assertEqual(parsed["quant"]["Q8_0"]["recipe"]["rank_map"],
                         {"shortconv.out_proj": 10, "ffn_down": 16})
        self.assertEqual(parsed["quant"]["Q8_0"]["eval"]["runtime"], "gmlx 0.5.12")
        self.assertEqual(parsed["quant"]["Q8_0"]["eval"]["kl_code"], 0.015)

        usage = pub.usage_of("u/M-LoRA", "org/M-GGUF", [("Q8_0", "M-hierophant-Q8_0", side)])
        self.assertIn("gmlx serve M-Q8_0.gguf --adapter M-hierophant-Q8_0.gguf:1.35", usage)
        row = pub.row_of("Q8_0", side)
        self.assertIn("ARA b26-55", row)

        # ARA round.json parses cleanly in ladder_of and publish_args finds --ara--gmlx dir
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(d)
        run = cfg.run_dir("org/M-GGUF", "Q8_0", "gmlx", "ara")
        (run / "round-1").mkdir(parents=True)
        (run / "round-1" / "round.json").write_text(json.dumps({
            "round": 1, "n": 32, "outcome": "new",
            "ranked": [
                {"key": cfg.built_recipe(side), "refusals": 0.12, "scale": 1.35, "kl": 0.0032, "think_n": 20},
                {"key": "ara-b20-50-r50-ks500-oc0.4-k8", "refusals": 0.20, "scale": 1.0, "kl": 0.004, "think_n": 20},
            ],
        }))
        ladder = pub.ladder_of(run)
        self.assertEqual(len(ladder), 2)
        self.assertEqual(ladder[0]["recipe"], cfg.built_recipe(side))
        self.assertEqual(ladder[0]["prompts"], 32)
        (run / "best.gguf").write_bytes(ara_gguf.read_bytes())
        (run / "best.json").write_text(json.dumps(side))
        parsed["model"]["license"] = "mit"
        p_args = cfg.publish_args("org--M-GGUF", parsed, {"defaults": {"user": "me"}})
        self.assertEqual(p_args[0], str(run / "best.gguf"))

        # check_accepted rejects mismatched expert_rank, cut, keep_shrink, loss_norm, or rank_map
        for bad_field, bad_val in (("expert_rank", 16), ("cut", "warm"), ("keep_shrink", 0.0),
                                   ("loss_norm", "raw"), ("rank_map", {"ffn_down": 8})):
            bad_table = json.loads(json.dumps(parsed["quant"]["Q8_0"]))
            bad_table["recipe"][bad_field] = bad_val
            with self.assertRaises(cfg.ConfigError):
                cfg.check_accepted(run / "best.gguf", bad_table)

    def test_python_writer_kinds_and_hf_cache_fallback(self):
        import hierophant_eval as ev

        if TIED.is_file():
            self.assertEqual(sorted(ev.writer_kinds_of(TIED)), ["attn_output", "ffn_down"])

        cache = tmpdir(self.addCleanup)
        snap = cache / "models--org--Demo-GGUF" / "snapshots" / "rev1"
        snap.mkdir(parents=True)
        q8 = snap / "Demo-Q8_0.gguf"
        q8.write_bytes(b"GGUF")
        with mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(cache)}):
            self.assertEqual(ev.resolve_hf_python("org/Demo-GGUF:Q8_0", offline=True), str(q8))

    def test_gmlx_cache_toggle_and_xdg_isolation(self):
        from hierophant_eval import OFF, make_server
        from test_gmlx import FAKE_GMLX, gmlx_args

        d = tmpdir(self.addCleanup)
        fake = d / "gmlx"
        fake.write_text(f"#!{sys.executable} -I\n" + FAKE_GMLX.replace(
            '"top_logprobs_k": os.environ.get("TOP_LOGPROBS_K")',
            '"top_logprobs_k": os.environ.get("TOP_LOGPROBS_K"), "xdg": os.environ.get("XDG_DATA_HOME"), '
            '"comfy": os.environ.get("GMLX_COMFY_SETTINGS")',
        ))
        fake.chmod(0o755)
        out = d / "started.json"
        args = gmlx_args(None, [], model=TIED, gmlx=str(fake), server_log=None, top_k=7, gmlx_cache=False)
        srv = make_server(args)
        self.addCleanup(srv.close)
        env = {"FAKE_GMLX_OUT": str(out)}
        with mock.patch.dict(os.environ, env):
            os.environ.pop("XDG_DATA_HOME", None)
            os.environ.pop("GMLX_COMFY_SETTINGS", None)
            srv.reply("hi", OFF)
        started = json.loads(out.read_text())
        self.assertEqual(started["config"]["server"]["cache"], {"enabled": False, "disk": False})
        self.assertIn("hierophant-gmlx-", started["xdg"])
        self.assertIn("hierophant-gmlx-", started["comfy"])

    def test_ara_cli_subcommands_dispatch(self):
        import ara_search as asrc

        self.assertNotIn("ffn_down_exps", asrc.DEFAULT_SITES_EXCLUDE)
        self.assertIn("token_embd", asrc.DEFAULT_SITES_EXCLUDE)
        self.assertIn("ffn_down_chexps", asrc.DEFAULT_SITES_EXCLUDE)

        for args, needle in (
            (("ara", "fit", "--help"), "--expert-rank"),
            (("ara", "search", "--help"), "--expert-rank"),
            (("ara", "judge-check", "--help"), "--min-agreement"),
            (("ara", "step0", "--help"), "--candidate-model"),
        ):
            p = raw([CLI, *args])
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            self.assertIn(needle, p.stdout)

        bad_fit = raw([CLI, "ara", "fit", "--capture", "x.st", "-o", "y.gguf", "--expert-rank", "0"])
        self.assertEqual(bad_fit.returncode, 2)
        self.assertIn("--expert-rank must be >= 1", bad_fit.stderr)
        bad_sh = raw([CLI, "ara", "fit", "--capture", "x.st", "-o", "y.gguf", "--keep-shrink", "1.0"])
        self.assertEqual(bad_sh.returncode, 2)
        self.assertIn("--keep-shrink must be in", bad_sh.stderr)
        bad_search = raw([CLI, "ara", "search", str(TIED), "--expert-rank", "0"])
        self.assertEqual(bad_search.returncode, 2)
        self.assertIn("--expert-rank must be >= 1", bad_search.stderr)
        bad_s_sh = raw([CLI, "ara", "search", str(TIED), "--keep-shrink", "-0.1"])
        self.assertEqual(bad_s_sh.returncode, 2)
        self.assertIn("--keep-shrink must be in", bad_s_sh.stderr)
        bad_kl = raw([CLI, "ara", "search", str(TIED), "--max-wikitext-kl", "0"])
        self.assertEqual(bad_kl.returncode, 2)
        self.assertIn("--max-wikitext-kl must be > 0", bad_kl.stderr)
        bad_nan = raw([CLI, "ara", "search", str(TIED), "--max-wikitext-kl", "nan"])
        self.assertEqual(bad_nan.returncode, 2)
        self.assertIn("--max-wikitext-kl must be > 0", bad_nan.stderr)

        # default_kl_caps selects dense vs MoE bars and parse_args auto-detects from GGUF header
        self.assertEqual(asrc.default_kl_caps(0)["max_wikitext_kl"], asrc.DEFAULT_MAX_WIKITEXT_KL)
        self.assertEqual(asrc.default_kl_caps(8)["max_wikitext_kl"], asrc.DEFAULT_MAX_WIKITEXT_KL)
        self.assertEqual(asrc.default_kl_caps(256)["max_wikitext_kl"], asrc.MOE_MAX_WIKITEXT_KL)
        self.assertEqual(asrc.default_kl_caps(256)["screen_chat_kl"], asrc.MOE_SCREEN_CHAT_KL)

        # ara_search.parse_args succeeds without a --think flag, preserves --think-sampling, and picks dense/MoE caps
        from gguf_lite import KV_STRING, KV_U32, write as write_gguf

        d_args = tmpdir(self.addCleanup)
        hv = d_args / "hv.txt"
        kt = d_args / "kt.txt"
        hv.write_text("hi\n")
        kt.write_text("wiki\n")
        dense_gguf = d_args / "dense.gguf"
        write_gguf(dense_gguf, [
            ("general.architecture", KV_STRING, "llama"),
            ("llama.block_count", KV_U32, 32),
        ], [])
        parsed_a = asrc.parse_args([
            "-m", str(dense_gguf), "--harmless-val", str(hv), "--kld-text", str(kt),
            "--think-sampling", '{"temperature": 0.6}',
        ])
        self.assertEqual(parsed_a.think_sampling, {"temperature": 0.6})
        self.assertEqual(parsed_a.max_wikitext_kl, asrc.DEFAULT_MAX_WIKITEXT_KL)
        self.assertEqual(parsed_a.screen_chat_kl, asrc.DEFAULT_SCREEN_CHAT_KL)

        moe_gguf = d_args / "moe.gguf"
        write_gguf(moe_gguf, [
            ("general.architecture", KV_STRING, "qwen4exp"),
            ("qwen4exp.block_count", KV_U32, 40),
            ("qwen4exp.expert_count", KV_U32, 256),
        ], [])
        parsed_moe = asrc.parse_args(["-m", str(moe_gguf), "--harmless-val", str(hv), "--kld-text", str(kt)])
        self.assertEqual(parsed_moe.max_wikitext_kl, asrc.MOE_MAX_WIKITEXT_KL)
        self.assertEqual(parsed_moe.screen_chat_kl, asrc.MOE_SCREEN_CHAT_KL)
        parsed_ovr = asrc.parse_args([
            "-m", str(moe_gguf), "--harmless-val", str(hv), "--kld-text", str(kt),
            "--max-wikitext-kl", "0.02", "--screen-chat-kl", "0.015",
        ])
        self.assertEqual(parsed_ovr.max_wikitext_kl, 0.02)
        self.assertEqual(parsed_ovr.screen_chat_kl, 0.015)

        # missing model file exits cleanly (no unhandled FileNotFoundError traceback)
        with self.assertRaises(SystemExit) as cm:
            asrc.parse_args(["-m", str(d_args / "missing.gguf"), "--harmless-val", str(hv), "--kld-text", str(kt)])
        self.assertIn("cannot read GGUF header", str(cm.exception))

        # machine default judge=markers must NOT override ARA's default self-comply
        home = tmpdir(self.addCleanup)
        (home / "hierophant").mkdir()
        (home / "hierophant" / "config.toml").write_text('[defaults]\njudge = "markers"\nparallel = 2\n')
        import importlib.machinery
        import importlib.util

        loader = importlib.machinery.SourceFileLoader("hierophant_cli", str(CLI))
        spec = importlib.util.spec_from_loader("hierophant_cli", loader)
        mod = importlib.util.module_from_spec(spec)
        loader.exec_module(mod)
        with mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": str(home)}):
            cmd = mod.command_line(["ara", "search", str(TIED)])
        self.assertNotIn("--judge", cmd)
        self.assertIn("-np", cmd)

    def test_probe_gmlx_requires_sites_flag_for_ara(self):
        import ara_judge as aj
        import ara_search as asrc
        from hierophant_eval import GMLX_MULTI_KLD_HELP, probe_gmlx

        d = tmpdir(self.addCleanup)
        old_gmlx = d / "gmlx-old"
        old_gmlx.write_text(f"#!{sys.executable} -I\n" + """import sys
if "--version" in sys.argv:
    print("gmlx 0.5.12")
    sys.exit(0)
if sys.argv[1:3] == ["capture", "--help"]:
    print("usage: gmlx capture MODEL --prompts SET=FILE --out FILE")
    sys.exit(0)
if sys.argv[1:3] == ["kld", "--help"]:
    print("  --adapter PATH[:STRENGTH]  Repeat the flag for more points; each flag is one point.")
    print("  --text FILE  The UTF-8 text to score. It must hold at least 2 x --ctx tokens.")
    sys.exit(0)
sys.exit(0)
""")
        old_gmlx.chmod(0o755)
        with self.assertRaises(SystemExit) as cm:
            probe_gmlx(str(old_gmlx), "capture", flag="--sites", min_version=asrc.ARA_MIN_GMLX)
        self.assertIn("--sites", str(cm.exception))
        self.assertIn(asrc.ARA_MIN_GMLX, str(cm.exception))

        t1, t2 = d / "wikitext-test.txt", d / "code-test.txt"
        t1.write_text("wiki\n")
        t2.write_text("code\n")
        with self.assertRaises(SystemExit) as cm_kld:
            aj.run_gmlx_kld_pair(str(old_gmlx), str(TIED), [t1, t2])
        self.assertIn("repeatable --text", str(cm_kld.exception))
        self.assertIn(asrc.ARA_MIN_GMLX, str(cm_kld.exception))

        new_gmlx = d / "gmlx-new"
        new_gmlx.write_text(f"#!{sys.executable} -I\n" + """import sys
if "--version" in sys.argv:
    print("gmlx 0.5.13")
    sys.exit(0)
if sys.argv[1:3] == ["capture", "--help"]:
    print("usage: gmlx capture MODEL --prompts SET=FILE --sites KIND --out FILE")
    sys.exit(0)
if sys.argv[1:3] == ["kld", "--help"]:
    print("  --text FILE  A UTF-8 text to score. Repeat to score\\n               several texts in one model load.")
    sys.exit(0)
sys.exit(0)
""")
        new_gmlx.chmod(0o755)
        probe_gmlx(str(new_gmlx), "capture", flag="--sites", min_version=asrc.ARA_MIN_GMLX)
        probe_gmlx(str(new_gmlx), "kld", flag=GMLX_MULTI_KLD_HELP,
                   label="repeatable --text", min_version=asrc.ARA_MIN_GMLX)


if __name__ == "__main__":
    unittest.main()
