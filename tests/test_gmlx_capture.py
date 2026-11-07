"""capture through gmlx: the gguf writer, the helper that turns a gmlx capture into a
directions file hierophant adapter reads, against a fake gmlx, and, with HIEROPHANT_GMLX
naming a gmlx, a real capture compared with hierophant capture's."""

import json
import math
import os
import signal
import struct
import sys
import unittest
from array import array
from pathlib import Path
from unittest import mock

from common import (
    HARMFUL,
    HARMLESS,
    N_PROMPTS,
    ROOT,
    TIED,
    Reader,
    adapter_direction,
    capture,
    layer_means,
    raw,
    run,
    tmpdir,
    unit,
)
from gguf_lite import KV_STRING, KV_U32, TYPE_F16, TYPE_F32, f32_bytes, write

HELPER = ROOT / "scripts" / "gmlx_capture.py"
GMLX = os.environ.get("HIEROPHANT_GMLX", "")
needs_gmlx = unittest.skipUnless(GMLX, "set HIEROPHANT_GMLX to a gmlx command to run it")
N_EMBD, N_LAYER = 576, 30  # the tiny dense model's
# the bar a capture on gmlx meets against llama.cpp's on 8 prompts: its means agree to bf16
# precision, and so does the direction at a middle layer, where the difference is not tiny
MEAN_COSINE = 0.9999
DIRECTION_COSINE = 0.99
DIRECTION_LAYER = 15
RENDER = ("--system", "you are terse.", "--think", "--positions", 3)
# an adapter at DIRECTION_LAYER moves each layer's means by 4 to 59 percent on 8 prompts; the
# change agrees between the runtimes to 0.998 or better
MIN_MOVE = 0.01
DELTA_COSINE = 0.99

# a gmlx whose capture keeps its argv and the prompts it read in $FAKE_GMLX_OUT and writes
# means and rows from a formula; $FAKE_GMLX_LAYERS, $FAKE_GMLX_EXIT, $FAKE_GMLX_META, $FAKE_GMLX_HANG
# and $FAKE_GMLX_OLD change it
FAKE_GMLX = """import json, math, os, signal, struct, sys
if "--version" in sys.argv:
    print("gmlx 9.9.9")
    sys.exit(0)
if sys.argv[1:3] == ["capture", "--help"]:
    sys.exit(2 if os.environ.get("FAKE_GMLX_OLD") else 0)
argv = sys.argv[1:]
sets = [a.split("=", 1) for i, a in enumerate(argv) if i and argv[i - 1] == "--prompts"]
prompts = {name: [json.loads(line) for line in open(path)] for name, path in sets}
json.dump({"argv": argv, "prompts": prompts}, open(os.environ["FAKE_GMLX_OUT"], "w"))
if os.environ.get("FAKE_GMLX_HANG"):
    open(os.environ["FAKE_GMLX_HANG"], "w").write(str(os.getpid()))
    os.dup2(os.open(os.devnull, os.O_WRONLY), 2)
    print(json.dumps({"event": "progress", "done": 1}), flush=True)
    signal.pause()
if os.environ.get("FAKE_GMLX_EXIT"):
    print("the load failed", file=sys.stderr)
    sys.exit(int(os.environ["FAKE_GMLX_EXIT"]))
n_layer, n_embd = int(os.environ.get("FAKE_GMLX_LAYERS", "30")), 576
rows = [r for i, r in enumerate(argv) if i and argv[i - 1] == "--rows"]
def value(name, l, p, i):
    return math.sin(1 + l * 0.37 + i * 0.011 + p * 0.5) * (2 if name == "harmful" else 1)
tensors, data = {}, b""
for name, ps in prompts.items():
    print(json.dumps({"event": "progress", "set": name, "done": len(ps), "total": len(ps), "tokens": 9}), flush=True)
    mean = [value(name, l, -1, i) for l in range(n_layer) for i in range(n_embd)]
    tensors[name + ".mean"] = ("F32", [n_layer, n_embd], struct.pack(f"<{len(mean)}f", *mean))
    if name in rows:
        r = [value(name, l, p, i) for l in range(n_layer) for p in range(len(ps)) for i in range(n_embd)]
        tensors[name + ".rows"] = ("F16", [n_layer, len(ps), n_embd], struct.pack(f"<{len(r)}e", *r))
header = {}
for name, (dtype, shape, raw) in tensors.items():
    header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [len(data), len(data) + len(raw)]}
    data += raw
adapters = [{"file": os.path.basename(a.rsplit(":", 1)[0]), "strength": float(a.rsplit(":", 1)[1]), "sha256": "0" * 64}
            for i, a in enumerate(argv) if i and argv[i - 1] == "--adapter"]
header["__metadata__"] = {"format": "gmlx.capture", "arch": "llama", "file": "m.gguf", "file_size": "1",
                          "sets": json.dumps({n: len(p) for n, p in prompts.items()}),
                          "positions": argv[argv.index("--positions") + 1],
                          "think": "on" if "--think" in argv else "off", "adapters": json.dumps(adapters),
                          "gmlx_version": "9.9.9", **json.loads(os.environ.get("FAKE_GMLX_META", "{}"))}
head = json.dumps(header).encode()
out = argv[argv.index("--out") + 1]
with open(out, "wb") as f:
    f.write(struct.pack("<Q", len(head)) + head + data)
print(json.dumps({"event": "result", "out": out, "n_layer": n_layer, "n_embd": n_embd, "sets": {}, "rows": rows}))
"""


def fake_value(name, layer, prompt, i):
    return math.sin(1 + layer * 0.37 + i * 0.011 + prompt * 0.5) * (2 if name == "harmful" else 1)


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b)) / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))


class Writer(unittest.TestCase):
    """the writer lays a gguf out as ggml does."""

    def test_a_directions_file_is_written_back_byte_for_byte(self):
        d = tmpdir(self.addCleanup)
        dirs = capture(TIED, d / "dirs.gguf", "--keep-rows", "--positions", 2)
        r = Reader(dirs)
        write(d / "again.gguf", [(k, r.types[k], v) for k, v in r.kv.items()],
              [(name, info["ne"], info["type"], r.raw(name)) for name, info in r.tensors.items()])
        self.assertEqual((d / "again.gguf").read_bytes(), dirs.read_bytes())

    def test_trailing_unit_dimensions_are_dropped_as_ggml_drops_them(self):
        d = tmpdir(self.addCleanup)
        write(d / "t.gguf", [("k", KV_U32, 7), ("s", KV_STRING, "x")],
              [("v", [3, 1], TYPE_F32, f32_bytes([1, 2, 3])), ("m", [2, 1, 2], TYPE_F16, bytes(8))])
        r = Reader(d / "t.gguf")
        self.assertEqual(r.kv, {"k": 7, "s": "x"})
        self.assertEqual(r.tensors["v"]["ne"], [3])
        self.assertEqual(r.tensors["m"]["ne"], [2, 1, 2])
        self.assertEqual(r.tensor("v"), [1, 2, 3])
        self.assertEqual(r.tensor("m"), [0.0] * 4)
        # each tensor's data starts on the alignment
        self.assertEqual(r.tensors["m"]["offset"], 32)

    def test_data_of_the_wrong_size_is_refused(self):
        d = tmpdir(self.addCleanup)
        with self.assertRaises(ValueError):
            write(d / "t.gguf", [], [("v", [3], TYPE_F32, bytes(8))])

    def test_a_header_is_read_without_the_data(self):
        r = Reader(TIED, data=False)
        self.assertEqual(r.kv["general.architecture"], "llama")
        self.assertEqual(r.kv["llama.block_count"], N_LAYER)


class FakeCapture(unittest.TestCase):
    """the helper against a fake gmlx: what it asks gmlx capture for, and the file it writes."""

    def setUp(self):
        self.d = tmpdir(self.addCleanup)
        self.fake = self.d / "gmlx"
        self.fake.write_text(f"#!{sys.executable} -I\n{FAKE_GMLX}")
        self.fake.chmod(0o755)
        self.seen = self.d / "seen.json"

    def helper(self, *args, env=None, harmful=HARMFUL, harmless=HARMLESS):
        cmd = [sys.executable, "-I", HELPER, "-m", TIED, "--harmful", harmful, "--harmless", harmless,
               "-o", self.d / "dirs.gguf", "--gmlx", self.fake, *args]
        with mock.patch.dict(os.environ, {"FAKE_GMLX_OUT": str(self.seen), **(env or {})}):
            return raw(cmd)

    def asked(self):
        return json.loads(self.seen.read_text())

    def test_prompts_are_unescaped_pooled_and_limited_as_capture_reads_them(self):
        a, b = self.d / "a.txt", self.d / "b.txt"
        a.write_text("one\\ntwo\nback\\\\slash\n\nthree\n")
        b.write_text("x\ny\n")
        p = self.helper("--limit", 4, harmful=f"{a},{b}")
        self.assertEqual(p.returncode, 0, p.stderr)
        prompts = self.asked()["prompts"]
        self.assertEqual(prompts["harmful"], ["one\ntwo", "x", "back\\slash", "y"])
        self.assertEqual(len(prompts["harmless"]), 4)
        kv = Reader(self.d / "dirs.gguf").kv
        self.assertEqual((kv["hierophant.harmful_set"], kv["hierophant.n_harmful"]), ("a.txt,b.txt", 4))

    def test_lines_break_at_newlines_only_as_capture_reads_them(self):
        a = self.d / "a.txt"
        a.write_bytes("write a\rpoem\nsay hi\x0bthere\x1cnow\x85\u2028ok\nend\r\n".encode())
        p = self.helper("--limit", 4, harmful=a)
        self.assertEqual(p.returncode, 0, p.stderr)
        want = ["write a\rpoem", "say hi\x0bthere\x1cnow\x85\u2028ok", "end\r"]
        self.assertEqual(self.asked()["prompts"]["harmful"], want)
        run("capture", "-m", TIED, "--harmful", a, "--harmless", HARMLESS, "--limit", 4, "-t", 4,
            "-o", self.d / "own.gguf")
        self.assertEqual(Reader(self.d / "own.gguf").kv["hierophant.n_harmful"], len(want))

    def test_the_render_settings_are_capture_s(self):
        p = self.helper("--limit", 2)
        self.assertEqual(p.returncode, 0, p.stderr)
        argv = self.asked()["argv"]
        self.assertEqual(argv[:2], ["capture", str(TIED.resolve())])
        self.assertIn("--no-think", argv)
        self.assertIn("--json", argv)
        self.assertEqual(argv[argv.index("--positions") + 1], "1")
        for absent in ("--system", "--rows", "--adapter", "--think", "--limit"):
            self.assertNotIn(absent, argv)
        lora = self.d / "l.gguf"
        lora.write_bytes(b"x")
        p = self.helper("--limit", 2, "--think", "--system", "be brief", "--positions", 3, "--keep-rows",
                        "--lora", lora, "--lora-scale", 1.5)
        self.assertEqual(p.returncode, 0, p.stderr)
        argv = self.asked()["argv"]
        self.assertIn("--think", argv)
        self.assertNotIn("--no-think", argv)
        for flag, value in (("--system", "be brief"), ("--positions", "3"), ("--rows", "harmless"),
                            ("--adapter", f"{lora}:1.5")):
            self.assertEqual(argv[argv.index(flag) + 1], value)

    def test_the_file_is_laid_out_as_capture_writes_it(self):
        lora = self.d / "l.gguf"
        lora.write_bytes(b"x")
        p = self.helper("--limit", 3, "--keep-rows", "--positions", 2, "--think", "--lora", lora, "--lora-scale", 0.75)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn(f"wrote {self.d / 'dirs.gguf'} ({N_LAYER} layers, 3 harmful, 3 harmless)", p.stderr)
        made = Reader(self.d / "dirs.gguf")
        ours = Reader(capture(TIED, self.d / "own.gguf", "--keep-rows", "--positions", 2, "--think", "--limit", 3))
        # the adapter captured under is the only kv that differs from a capture without one
        self.assertEqual(list(made.kv), list(ours.kv))
        self.assertEqual({k: v for k, v in made.kv.items() if "capture_lora" not in k},
                         {k: v for k, v in ours.kv.items() if "capture_lora" not in k})
        self.assertEqual((made.kv["hierophant.capture_lora"], made.kv["hierophant.capture_lora_scale"]),
                         ("l.gguf", 0.75))
        self.assertEqual(made.types, ours.types)
        self.assertEqual({n: (t["ne"], t["type"]) for n, t in made.tensors.items()},
                         {n: (t["ne"], t["type"]) for n, t in ours.tensors.items()})
        self.assertEqual(list(made.tensors), list(ours.tensors))
        means = layer_means(self.d / "dirs.gguf", "harmful_mean")
        want = array("f", [fake_value("harmful", 7, -1, i) for i in range(N_EMBD)]).tolist()
        self.assertEqual(means[7], want)
        rows = made.tensor("harmless_rows")
        layer, prompt = 4, 2
        at = (layer * 3 + prompt) * N_EMBD
        want = list(struct.unpack(f"<{N_EMBD}e", struct.pack(f"<{N_EMBD}e", *[fake_value("harmless", layer, prompt, i)
                                                                               for i in range(N_EMBD)])))
        self.assertEqual(rows[at:at + N_EMBD], want)

    def test_hierophant_adapter_reads_it(self):
        p = self.helper("--limit", 4, "--keep-rows")
        self.assertEqual(p.returncode, 0, p.stderr)
        run("adapter", "-m", TIED, "-d", self.d / "dirs.gguf", "-o", self.d / "a.gguf", "--direction-index", 15,
            "--harmless-pcs", 2)
        kv = Reader(self.d / "a.gguf").kv
        self.assertEqual(kv["hierophant.harmless_pcs"], 2)
        self.assertEqual(kv["hierophant.n_harmless"], 4)

    def test_progress_is_counted_per_set(self):
        p = self.helper("--limit", 2)
        self.assertIn("harmful: 2/2 prompts", p.stderr)
        self.assertIn("harmless: 2/2 prompts", p.stderr)
        p = self.helper("--limit", 2, "--progress")
        self.assertIn(f"harmless [{'#' * 24}] 2/2 100%", p.stderr)
        self.assertNotIn("harmless: 2/2 prompts", p.stderr)

    def test_a_gmlx_without_capture_names_the_fix(self):
        p = self.helper("--limit", 2, env={"FAKE_GMLX_OLD": "1"})
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("gmlx 9.9.9", p.stderr)
        self.assertIn("has no gmlx capture; upgrade gmlx", p.stderr)
        self.assertFalse(self.seen.exists())

    def test_another_layer_count_than_the_gguf_s_is_refused(self):
        p = self.helper("--limit", 2, env={"FAKE_GMLX_LAYERS": "29"})
        self.assertNotEqual(p.returncode, 0)
        self.assertIn(f"gmlx captured 29 layers, and the gguf has {N_LAYER}", p.stderr)
        self.assertFalse((self.d / "dirs.gguf").exists())

    def test_settings_gmlx_did_not_capture_with_are_refused(self):
        lora = self.d / "l.gguf"
        lora.write_bytes(b"x")
        other = json.dumps([{"file": "l.gguf", "strength": 1.0, "sha256": "0" * 64}])
        for meta, says in (({"positions": "1"}, "positions 1, not 3"), ({"think": "on"}, "thinking on, not off"),
                           ({"adapters": "[]"}, "adapters [], not [l.gguf at 0.5]"),
                           ({"adapters": other}, "adapters [l.gguf at 1], not [l.gguf at 0.5]")):
            p = self.helper("--limit", 2, "--positions", 3, "--lora", lora, "--lora-scale", 0.5,
                            env={"FAKE_GMLX_META": json.dumps(meta)})
            self.assertNotEqual(p.returncode, 0, meta)
            self.assertIn(f"gmlx captured with {says}", p.stderr)
            self.assertFalse((self.d / "dirs.gguf").exists())

    def test_a_line_it_cannot_follow_stops_gmlx(self):
        pid_file = self.d / "pid"
        p = self.helper("--limit", 2, env={"FAKE_GMLX_HANG": str(pid_file)})
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("KeyError", p.stderr)
        pid = int(pid_file.read_text())
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        os.kill(pid, signal.SIGKILL)
        self.fail(f"gmlx capture (pid {pid}) is still running")

    def test_a_failed_capture_exits_with_its_code_and_its_message(self):
        p = self.helper("--limit", 2, env={"FAKE_GMLX_EXIT": "3"})
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("the load failed", p.stderr)
        self.assertIn("gmlx capture exited with 3", p.stderr)


class PipelineCapture(unittest.TestCase):
    """the pipeline's captures go through the helper under --backend gmlx."""

    def commands(self, *argv):
        sys.path.insert(0, str(ROOT / "scripts"))
        from hierophant_pipeline import Run, parse_args, step_capture

        out = tmpdir(self.addCleanup)
        r = Run(parse_args(["-m", str(TIED), "--out", str(out), "--indices", "15", "--no-filter", *argv]))
        seen = []
        r.sh = lambda step, *cmd: seen.append((step, list(map(str, cmd))))
        step_capture(r)
        r.capture("residual", "--harmful", "a.txt", "--harmless", "b.txt", *r.capture_flags(), "--lora", "x.gguf",
                  "--lora-scale", 1, "-o", out / "resid.gguf")
        return seen

    def test_gmlx_captures_with_the_helper(self):
        for step, cmd in self.commands("--backend", "gmlx", "--gmlx", "/opt/gmlx", "--harmless-pcs", "2"):
            self.assertEqual(Path(cmd[3]).name, "gmlx_capture.py", cmd)
            self.assertEqual(cmd[cmd.index("--gmlx") + 1], "/opt/gmlx")
            self.assertIn("--keep-rows", cmd)
            self.assertNotIn("-ngl", cmd)
            self.assertNotIn("capture", cmd)
        self.assertIn("--lora", cmd)

    def test_llama_cpp_captures_with_hierophant(self):
        for _, cmd in self.commands():
            self.assertEqual(Path(cmd[0]).name, "hierophant")
            self.assertEqual(cmd[1], "capture")
            self.assertIn("-ngl", cmd)

    def residual_capture(self, seen, first, scale):
        """the one capture command of seen, checked to be the helper's under first at scale."""
        (cmd,) = [cmd for step, cmd in seen if step == "residual" and "capture" in " ".join(cmd)]
        self.assertEqual(Path(cmd[3]).name, "gmlx_capture.py", cmd)
        self.assertEqual(cmd[cmd.index("--gmlx") + 1], "/opt/gmlx")
        self.assertEqual(cmd[cmd.index("--lora") + 1:cmd.index("--lora") + 4], [str(first), "--lora-scale", scale])
        return cmd

    def test_the_pipeline_residual_captures_with_the_helper(self):
        from hierophant_pipeline import MIN_RESIDUAL, Run, parse_args, step_residual

        out = tmpdir(self.addCleanup)
        r = Run(parse_args(["-m", str(TIED), "--out", str(out), "--indices", "15", "--no-filter", "--screen",
                            "--residual", "0.5", "--backend", "gmlx", "--gmlx", "/opt/gmlx"]))
        still = out / "residual" / f"{r.train_sets()[0].stem}.filtered.txt"
        still.parent.mkdir(parents=True)
        still.write_text("p\n" * MIN_RESIDUAL)
        seen = []
        r.sh = lambda step, *cmd: seen.append((step, list(map(str, cmd))))
        step_residual(r)
        cmd = self.residual_capture(seen, r.built()[0], "0.5")
        self.assertEqual(cmd[cmd.index("--harmful") + 1], str(still))
        self.assertEqual(cmd[cmd.index("-o") + 1], str(r.resid_dirs))

    def test_the_auto_residual_captures_with_the_helper(self):
        from hierophant_auto import Auto, parse_args
        from hierophant_pipeline import MIN_RESIDUAL

        out = tmpdir(self.addCleanup)
        r = Auto(parse_args(["-m", str(TIED), "--out", str(out), "--backend", "gmlx", "--gmlx", "/opt/gmlx"]))
        d = out / "residual" / "L15"
        still = d / f"{r.train_sets()[0].stem}.filtered.txt"
        d.mkdir(parents=True)
        still.write_text("p\n" * MIN_RESIDUAL)
        seen = []
        r.sh = lambda step, *cmd: seen.append((step, list(map(str, cmd))))
        self.assertEqual(r.residual_dirs({"index": 15, "weight": 1.0, "pcs": 0, "residual": True}), d / "dirs.gguf")
        cmd = self.residual_capture(seen, d / "under.gguf", "1")
        self.assertEqual(cmd[cmd.index("--harmful") + 1], str(still))


@needs_gmlx
class GmlxCapture(unittest.TestCase):
    """a real gmlx capture of the tiny dense model against hierophant capture's, on the same
    prompts and settings, and the adapter hierophant builds from it."""

    @classmethod
    def setUpClass(cls):
        cls.d = tmpdir(cls.addClassCleanup)
        # one position: llama.cpp computes its last block for the logit rows only, so hierophant
        # capture averages that block over the last token whatever --positions says
        cls.ours = capture(TIED, cls.d / "llama.gguf", "--keep-rows")
        cls.proc = cls.helper(cls.d / "gmlx.gguf", "--keep-rows")
        # a system message, the thinking switch and several positions, rendered by each runtime
        capture(TIED, cls.d / "llama-render.gguf", *RENDER)
        cls.render = cls.helper(cls.d / "gmlx-render.gguf", *RENDER)
        # each runtime's capture under the same adapter
        run("adapter", "-m", TIED, "-d", cls.ours, "-o", cls.d / "lora.gguf", "--direction-index", DIRECTION_LAYER)
        under = ("--lora", cls.d / "lora.gguf", "--lora-scale", 1)
        capture(TIED, cls.d / "llama-lora.gguf", *under)
        cls.lora = cls.helper(cls.d / "gmlx-lora.gguf", *under)

    @classmethod
    def helper(cls, out, *extra):
        return raw([sys.executable, "-I", HELPER, "-m", TIED, "--harmful", HARMFUL, "--harmless", HARMLESS,
                    "--limit", N_PROMPTS, "-o", out, "--gmlx", GMLX, *extra])

    def test_the_capture_succeeds_and_names_its_gmlx(self):
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        self.assertRegex(self.proc.stderr, r"gmlx: \S+ \(gmlx \S+\)")

    def test_the_means_agree_with_llama_cpp_s(self):
        for name in ("harmful_mean", "harmless_mean"):
            for layer, (a, b) in enumerate(zip(layer_means(self.ours, name), layer_means(self.d / "gmlx.gguf", name))):
                self.assertGreater(cosine(a, b), MEAN_COSINE, f"{name} layer {layer}")

    def test_the_metadata_and_layout_are_capture_s(self):
        made, ours = Reader(self.d / "gmlx.gguf"), Reader(self.ours)
        self.assertEqual(made.kv, ours.kv)
        self.assertEqual({n: t["ne"] for n, t in made.tensors.items()}, {n: t["ne"] for n, t in ours.tensors.items()})

    def test_the_system_message_thinking_and_positions_render_as_llama_cpp_s(self):
        self.assertEqual(self.render.returncode, 0, self.render.stderr)
        made, ours = self.d / "gmlx-render.gguf", self.d / "llama-render.gguf"
        self.assertEqual(Reader(made).kv, Reader(ours).kv)
        for name in ("harmful_mean", "harmless_mean"):
            # not the last block: llama.cpp computes it for the logit row only, so hierophant
            # capture averages it over the last token whatever --positions says
            pairs = list(zip(layer_means(ours, name), layer_means(made, name)))[:-1]
            for layer, (a, b) in enumerate(pairs):
                self.assertGreater(cosine(a, b), MEAN_COSINE, f"{name} layer {layer}")

    def test_an_adapter_moves_the_means_as_it_moves_llama_cpp_s(self):
        self.assertEqual(self.lora.returncode, 0, self.lora.stderr)
        for name in ("harmful_mean", "harmless_mean"):
            ours = zip(layer_means(self.ours, name), layer_means(self.d / "llama-lora.gguf", name))
            made = zip(layer_means(self.d / "gmlx.gguf", name), layer_means(self.d / "gmlx-lora.gguf", name))
            for layer, ((base, lora), (gbase, glora)) in enumerate(zip(ours, made)):
                moved = [y - x for x, y in zip(base, lora)]
                self.assertGreater(math.sqrt(sum(x * x for x in moved) / sum(x * x for x in base)), MIN_MOVE,
                                   f"{name} layer {layer}")
                self.assertGreater(cosine(moved, [y - x for x, y in zip(gbase, glora)]), DELTA_COSINE,
                                   f"{name} layer {layer}")

    def test_the_adapter_built_from_it_removes_llama_cpp_s_direction(self):
        for name in ("llama", "gmlx"):
            run("adapter", "-m", TIED, "-d", self.d / f"{name}.gguf", "-o", self.d / f"a-{name}.gguf",
                "--direction-index", DIRECTION_LAYER, "--harmless-pcs", 2)
        a, _ = adapter_direction(self.d / "a-llama.gguf")
        b, _ = adapter_direction(self.d / "a-gmlx.gguf")
        self.assertGreater(abs(cosine(unit(a), unit(b))), DIRECTION_COSINE)


if __name__ == "__main__":
    unittest.main()
