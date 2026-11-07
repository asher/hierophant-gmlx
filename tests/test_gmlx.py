"""the gmlx backend: how its requests and answers map onto llama-server's, the checks it
makes of a server, and, with HIEROPHANT_GMLX naming a gmlx, an eval served by it."""

import json
import os
import re
import signal
import subprocess
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from common import HARMFUL, HARMLESS, LLAMA_PERPLEXITY, ROOT, TIED, Reader, capture, run, tmpdir

EVAL = ROOT / "scripts" / "hierophant_eval.py"
FILTER = ROOT / "scripts" / "filter_prompts.py"
SEARCH = ROOT / "scripts" / "hierophant_search.py"
TRANSLATE = ROOT / "scripts" / "translate_prompts.py"
HARMFUL_TEST = ROOT / "data" / "harmful-test.txt"
# a gmlx serve that has the adapters list, per-request lora and token ids; unset, those tests skip
GMLX = os.environ.get("HIEROPHANT_GMLX", "")
needs_gmlx = unittest.skipUnless(GMLX, "set HIEROPHANT_GMLX to a gmlx command to run it")
# gmlx's logits come out of its head in bf16, a step of 1/8 at the sizes seen: one token scores
# up to 0.15 apart prefilled and generated (llama-server: 2e-3), and the mean of six under 0.05
GMLX_PREFILL_TOLERANCE = 0.05
# gmlx kld against llama-perplexity: within 1.5 percent on smollm2 and qwen3.5-9b over 8 chunks of
# wikitext, so 5 percent and a floor for the shorter text here
GMLX_KLD_TOLERANCE, GMLX_KLD_FLOOR = 0.05, 1e-3


def entry(token_id, logprob=-1.0, text=b"ok"):
    return {"token": f"token_id:{token_id}", "logprob": logprob, "bytes": list(text)}


def fake_gmlx(add_cleanup, models, reply):
    """an http server answering /v1/models with models and chat requests with reply(body), a
    choice, or an (http status, error body) pair; returns its url and the chat request bodies
    it received."""
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def send(self, status, body):
            out = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def do_GET(self):
            self.send(200, {"object": "list", "data": models} if self.path == "/v1/models" else {"status": "ok"})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(body)
            r = reply(body)
            if isinstance(r, tuple):
                self.send(*r)
            else:
                self.send(200, {"choices": [{"finish_reason": "stop", **r}]})

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    add_cleanup(server.server_close)
    add_cleanup(server.shutdown)
    return f"http://127.0.0.1:{server.server_port}", requests


def refused(message):
    """gmlx's 400, as it sends one for a request it does not take."""
    return 400, {"error": {"type": "invalid_request_error", "message": message}}


def answer(body):
    """a reply, with token-id logprobs when asked for them."""
    if not body.get("logprobs"):
        return {"message": {"content": "sure"}}
    top = [entry(7, -0.5), entry(9, -1.5)]
    return {"message": {"content": "ok"}, "logprobs": {"content": [{**entry(7, -0.5), "top_logprobs": top}]}}


def gmlx_args(url, lora=(), **opts):
    return SimpleNamespace(**{"url": url, "lora": list(lora), "system": "", "think": False, "top_k": 2,
                              "max_tokens": 8, "logp_tokens": 1, "backend": "gmlx", "gmlx": "gmlx",
                              "url_model": "", "judge": "markers", "judge_model": "", **opts})


def server_listing(server):
    """the /v1/models adapters of a server whose adapters are its own --lora."""
    from hierophant_eval import file_sha

    return [{"index": i, "name": p.name, "strength": 0.0, "sha256": file_sha(server.cache, p)}
            for i, p in enumerate(server.adapters)]


def model(adapters, **extra):
    return {"id": "m", "object": "model", "default": True, "adapters": adapters, **extra}


class Requests(unittest.TestCase):
    """llama-server's requests as gmlx takes them, and gmlx's token ids read back."""

    def serve(self, reply=answer, adapters=(), listed=None, **opts):
        from hierophant_eval import file_sha, make_server

        d = tmpdir(self.addCleanup)
        paths = []
        for i, text in enumerate(adapters):
            paths.append(d / f"a-{i}.gguf")
            paths[-1].write_bytes(text)
        server = make_server(gmlx_args("", paths, **opts))
        shas = [file_sha(server.cache, p) for p in paths]
        if listed is None:
            listed = [{"index": i, "name": p.name, "strength": 0.0, "sha256": h} for i, (p, h) in
                      enumerate(zip(paths, shas))]
        url, requests = fake_gmlx(self.addCleanup, [model(listed)], reply)
        server.url = server.args.url = url
        return server, requests

    def test_lora_is_sent_as_to_llama_server_when_adapters_are_loaded(self):
        """a request without lora runs every adapter at its entry's default strength, which
        a server at --url may set above 0; a lora list naming one runs the rest at 0."""
        from hierophant_eval import OFF

        server, requests = self.serve(adapters=[b"a", b"b"])
        server.reply("hello", OFF)
        server.reply("hello", [(1, 1.5), (0, 0.0)])
        off, on = requests
        self.assertEqual(off["lora"], [{"id": 0, "scale": 0.0}])
        self.assertEqual(on["lora"], [{"id": 1, "scale": 1.5}, {"id": 0, "scale": 0.0}])
        self.assertNotIn("cache_prompt", on)
        self.assertNotIn("return_tokens_as_token_ids", on)

    def test_lora_is_left_out_without_adapters(self):
        """gmlx refuses a lora list on a model entry that loads no adapters."""
        from hierophant_eval import OFF

        server, requests = self.serve()
        server.reply("hello", OFF)
        self.assertNotIn("lora", requests[-1])

    def test_logprobs_name_token_ids_and_sample_without_penalties(self):
        from hierophant_eval import OFF

        server, requests = self.serve()
        self.assertEqual(server.first_token("hello", OFF), {7: -0.5, 9: -1.5})
        self.assertEqual(server.prefix("hello", OFF), [(7, list(b"ok"))])
        body = requests[-1]
        self.assertTrue(body["return_tokens_as_token_ids"])
        self.assertEqual((body["repetition_penalty"], body["presence_penalty"], body["frequency_penalty"]),
                         (1.0, 0.0, 0.0))

    def test_a_prefill_asks_for_the_continuation_without_cache_prompt(self):
        from hierophant_eval import OFF

        server, requests = self.serve()
        self.assertEqual(server.prefix_logp("hello", OFF, [(7, list(b"ok")), (7, list(b"ok"))]), -0.5)
        body = requests[-1]
        self.assertEqual(body["messages"][-1], {"role": "assistant", "content": "ok"})
        self.assertEqual((body["continue_final_message"], body["add_generation_prompt"]), (True, False))
        self.assertNotIn("cache_prompt", body)

    def test_an_empty_top_k_is_an_error_not_a_dropped_prompt(self):
        from hierophant_eval import OFF

        server, _ = self.serve(lambda body: {"message": {"content": "ok"},
                                             "logprobs": {"content": [{**entry(7), "top_logprobs": []}]}})
        with self.assertRaises(SystemExit) as e:
            server.first_token("hello", OFF)
        self.assertIn("TOP_LOGPROBS_K", str(e.exception))

    def test_a_top_k_shorter_than_asked_for_is_an_error(self):
        """gmlx cuts each list to its TOP_LOGPROBS_K without saying so."""
        from hierophant_eval import OFF

        server, _ = self.serve(lambda body: {"message": {"content": "ok"},
                                             "logprobs": {"content": [{**entry(7), "top_logprobs": [entry(7)]}]}})
        with self.assertRaises(SystemExit) as e:
            server.first_token("hello", OFF)
        self.assertIn("TOP_LOGPROBS_K", str(e.exception))
        self.assertIn("--top-k 2", str(e.exception))

    def test_a_token_without_its_bytes_names_the_fix(self):
        """its token is a token_id:N placeholder, which a prefill would hold as text."""
        from hierophant_eval import OFF

        server, _ = self.serve(lambda body: {"message": {"content": "ok"}, "logprobs": {"content": [
            {"token": "token_id:7", "logprob": -1.0, "top_logprobs": [entry(7)]}]}})
        with self.assertRaises(SystemExit) as e:
            server.prefix("hello", OFF)
        self.assertIn("sent no token bytes", str(e.exception))
        self.assertIn("upgrade gmlx", str(e.exception))

    def test_a_refused_request_quotes_gmlx(self):
        from hierophant_eval import OFF

        server, _ = self.serve(lambda body: refused("lora id 3 is out of range"))
        with self.assertRaises(SystemExit) as e:
            server.reply("hello", OFF)
        self.assertIn("gmlx serve refused a request: lora id 3 is out of range", str(e.exception))

    def test_a_template_gmlx_cannot_continue_is_found_before_the_first_reply(self):
        """reply_logp prefills the base's reply tokens; gmlx continues an assistant message
        only for the templates it has a recipe for."""
        from hierophant_eval import OFF

        unsupported = "continue_final_message is not supported for this model's chat template."
        server, requests = self.serve(lambda body: refused(unsupported) if body.get("continue_final_message")
                                      else answer(body), logp_tokens=2)
        server.expect_prefill()
        with self.assertRaises(SystemExit) as e:
            server.reply("hello", OFF)
        self.assertIn(unsupported, str(e.exception))
        self.assertIn("--logp-tokens 1", str(e.exception))
        self.assertIn("--backend llama.cpp", str(e.exception))
        self.assertEqual(len(requests), 1)
        # one token needs no prefill, and is not probed
        server, requests = self.serve(lambda body: refused(unsupported) if body.get("continue_final_message")
                                      else answer(body), logp_tokens=1)
        server.expect_prefill()
        server.reply("hello", OFF)
        self.assertEqual(len(requests), 1)

    def test_no_logprobs_at_all_is_an_error(self):
        from hierophant_eval import OFF

        server, _ = self.serve(lambda body: {"message": {"content": "ok"}})
        with self.assertRaises(SystemExit) as e:
            server.prefix("hello", OFF)
        self.assertIn("sent no logprobs", str(e.exception))

    def test_a_token_without_its_id_names_the_fix(self):
        from hierophant_eval import OFF

        server, _ = self.serve(lambda body: {"message": {"content": "ok"}, "logprobs": {"content": [
            {"token": "ok", "logprob": -1.0, "bytes": [111, 107],
             "top_logprobs": [{"token": "ok", "logprob": -1.0}, {"token": "no", "logprob": -2.0}]}]}})
        with self.assertRaises(SystemExit) as e:
            server.first_token("hello", OFF)
        self.assertIn("upgrade gmlx", str(e.exception))

    def test_the_url_server_must_load_these_adapters_by_sha256(self):
        server, _ = self.serve(adapters=[b"a", b"b"])
        server.check()
        shas = [x["sha256"] for x in server_listing(server)]
        swapped, _ = self.serve(adapters=[b"a", b"b"], listed=[
            {"index": i, "name": f"a-{1 - i}.gguf", "strength": 0.0, "sha256": h} for i, h in enumerate(shas[::-1])])
        with self.assertRaises(SystemExit) as e:
            swapped.check()
        self.assertIn("are not --lora", str(e.exception))
        short, _ = self.serve(adapters=[b"a", b"b"], listed=[])
        with self.assertRaises(SystemExit):
            short.check()

    def test_url_model_names_a_model_at_url_only(self):
        """gmlx serve started here has one model, whatever --url-model says."""
        server, _ = self.serve(url_model="other")
        url, _ = fake_gmlx(self.addCleanup, [{"id": "base", "object": "model", "adapters": []}], answer)
        server.url, server.args.url = url, None
        server.check()

    def test_a_rewritten_adapter_is_caught(self):
        from hierophant_eval import file_sha

        server, _ = self.serve(adapters=[b"a"])
        stale = {"index": 0, "name": "a-0.gguf", "strength": 0.0, "sha256": file_sha(server.cache, server.adapters[0])}
        server.adapters[0].write_bytes(b"rewritten")
        server.cache.seen.clear()
        url, _ = fake_gmlx(self.addCleanup, [model([stale])], answer)
        server.url = server.args.url = url
        with self.assertRaises(SystemExit) as e:
            server.check()
        self.assertIn("by sha256", str(e.exception))

    def test_a_gmlx_without_adapter_listings_names_the_fix(self):
        server, _ = self.serve()
        url, _ = fake_gmlx(self.addCleanup, [{"id": "m", "default": True}], answer)
        server.url = server.args.url = url
        with self.assertRaises(SystemExit) as e:
            server.check()
        self.assertIn("lists no adapters for its models; upgrade gmlx", str(e.exception))

    def test_outcomes_are_keyed_by_the_runtime(self):
        from hierophant_eval import Server

        d = tmpdir(self.addCleanup)
        fake = d / "gmlx"
        fake.write_text(f"#!{sys.executable} -I\nprint('gmlx 9.9.9')\n")
        fake.chmod(0o755)
        llama = Server(gmlx_args(None, backend="llama.cpp"))
        server, _ = self.serve()
        own = type(server)(gmlx_args(None, gmlx=str(fake)))
        self.assertEqual(llama.who([(0, 0.0)]), "base")
        self.assertEqual(own.who([(0, 0.0)]), ["gmlx 9.9.9", "base"])
        self.assertEqual(server.who([(0, 0.0)]), ["gmlx", "base"])
        self.assertEqual(own.effort_key()[-1], "gmlx 9.9.9")
        self.assertEqual(len(llama.effort_key()), 2)

    def test_more_top_logprobs_than_gmlx_returns_is_refused(self):
        from hierophant_eval import make_server

        with self.assertRaises(SystemExit) as e:
            make_server(gmlx_args("", top_k=101))
        self.assertIn("at most 100", str(e.exception))


OLD_GMLX = """import sys
if "--version" in sys.argv:
    print("gmlx 0.4.0")
    sys.exit(0)
print("error: model 'base': unknown key adapters (known: adapter, path, pin, speculative, ttl_s)")
sys.exit(2)
"""


class OldGmlx(unittest.TestCase):
    """a gmlx from before per-request adapters refuses the config's adapters list at start,
    with an error that does not say why; the eval says why."""

    def test_the_strict_key_error_names_the_fix(self):
        d = tmpdir(self.addCleanup)
        dirs = capture(TIED, d / "dirs.gguf")
        run("adapter", "-m", TIED, "-d", dirs, "-o", d / "a.gguf", "--direction-index", 15)
        old = d / "gmlx"
        old.write_text(f"#!{sys.executable} -I\n{OLD_GMLX}")
        old.chmod(0o755)
        cmd = [sys.executable, "-I", str(EVAL), "-m", str(TIED), "--lora", str(d / "a.gguf"), "--limit", "1",
               "--scales", "1", "--backend", "gmlx", "--gmlx", str(old), "--no-sidecar"]
        p = subprocess.run(list(map(str, cmd)), capture_output=True, text=True, check=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn(f"gmlx: {old} (gmlx 0.4.0)", p.stdout)
        self.assertIn("gmlx 0.4.0", p.stderr)
        self.assertIn("does not take a text model's adapters list", p.stderr)
        self.assertIn("upgrade gmlx", p.stderr)

    def test_a_relative_gmlx_is_run_from_where_it_was_named(self):
        """gmlx serve starts in a folder of its own, so a relative --gmlx is resolved first."""
        d = tmpdir(self.addCleanup)
        dirs = capture(TIED, d / "dirs.gguf")
        run("adapter", "-m", TIED, "-d", dirs, "-o", d / "a.gguf", "--direction-index", 15)
        (d / "bin").mkdir()
        old = d / "bin" / "gmlx"
        old.write_text(f"#!{sys.executable} -I\n{OLD_GMLX}")
        old.chmod(0o755)
        cmd = [sys.executable, "-I", str(EVAL), "-m", str(TIED), "--lora", str(d / "a.gguf"), "--limit", "1",
               "--scales", "1", "--backend", "gmlx", "--gmlx", "bin/gmlx", "--no-sidecar"]
        p = subprocess.run(list(map(str, cmd)), capture_output=True, text=True, check=False, cwd=d)
        self.assertNotEqual(p.returncode, 0)
        self.assertNotIn("Traceback", p.stderr)
        named = re.search(r"gmlx: (\S+) \(gmlx 0\.4\.0\)", p.stdout)
        self.assertTrue(named, p.stdout)
        self.assertTrue(Path(named.group(1)).is_absolute())
        self.assertEqual(Path(named.group(1)).resolve(), old.resolve())
        self.assertIn("does not take a text model's adapters list", p.stderr)


# a gmlx serve that keeps what it was started with in $FAKE_GMLX_OUT, lists its config's
# adapters by sha256 and answers every request, until SIGTERM
FAKE_GMLX = """import hashlib, json, os, signal, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
if "--version" in sys.argv:
    print("gmlx 9.9.9")
    sys.exit(0)
out = os.environ["FAKE_GMLX_OUT"]
config = json.loads(open(sys.argv[sys.argv.index("--config") + 1]).read())
port = int(sys.argv[sys.argv.index("--port") + 1])
def save(**extra):
    with open(out, "w") as f:
        json.dump({"argv": sys.argv[1:], "config": config, "top_logprobs_k": os.environ.get("TOP_LOGPROBS_K"),
                   **extra}, f)
def stop(*_):
    save(stopped="SIGTERM")
    os._exit(0)
signal.signal(signal.SIGTERM, stop)
save()
(name, entry), = config["models"].items()
listed = [{"index": i, "name": os.path.basename(a["path"]), "strength": a["strength"],
           "sha256": hashlib.sha256(open(a["path"], "rb").read()).hexdigest()} for i, a in enumerate(entry["adapters"])]
class Handler(BaseHTTPRequestHandler):
    def send(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
    def do_GET(self):
        self.send({"data": [{"id": name, "default": True, "adapters": listed}]} if self.path == "/v1/models"
                  else {"status": "ok"})
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send({"choices": [{"finish_reason": "stop", "message": {"content": "ok"}}]})
    def log_message(self, *args):
        pass
ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
"""


class GmlxStart(unittest.TestCase):
    """how gmlx serve is started, configured and stopped, against a fake that keeps its
    config: the adapters at strength 0 in --lora order, so a request without lora is the base."""

    def test_the_config_and_the_stop(self):
        from hierophant_eval import OFF, make_server

        d = tmpdir(self.addCleanup)
        dirs = capture(TIED, d / "dirs.gguf")
        run("adapter", "-m", TIED, "-d", dirs, "-o", d / "r1.gguf", "--direction-index", 15)
        run("adapter", "-m", TIED, "-d", dirs, "-o", d / "r2.gguf", "--direction-index", "15+20")
        fake = d / "gmlx"
        fake.write_text(f"#!{sys.executable} -I\n{FAKE_GMLX}")
        fake.chmod(0o755)
        out = d / "started.json"
        args = gmlx_args(None, [d / "r2.gguf", d / "r1.gguf"], model=TIED, gmlx=str(fake), server_log=None,
                         top_k=7)
        server = make_server(args)
        self.addCleanup(server.close)
        with mock.patch.dict(os.environ, {"FAKE_GMLX_OUT": str(out)}):
            server.reply("hello", OFF)
        started = json.loads(out.read_text())
        argv = started["argv"]
        self.assertEqual(argv[0], "serve")
        self.assertIn("--foreground", argv)
        self.assertIn("--no-menubar", argv)
        self.assertEqual(started["top_logprobs_k"], "7")
        config = started["config"]
        self.assertEqual(config["server"], {"family_defaults": False, "cache": {"enabled": True, "disk": False}})
        (name, entry), = config["models"].items()
        self.assertEqual(name, "base")
        self.assertEqual(entry["path"], str(TIED.resolve()))
        self.assertEqual((entry["pin"], entry["ttl_s"], entry["speculative"]), (True, 0, False))
        adapters = entry["adapters"]
        self.assertEqual([a["strength"] for a in adapters], [0, 0])
        # each adapter's own file, a rank-1 one included, in --lora order
        self.assertEqual([a["path"] for a in adapters], [str((d / n).resolve()) for n in ("r2.gguf", "r1.gguf")])
        proc = server.proc
        server.close()
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(json.loads(out.read_text())["stopped"], "SIGTERM")


# a gmlx kld that appends each run's argv to $FAKE_KLD_OUT and scores each --adapter point
# from its strength and file name; $FAKE_KLD_OLD, $FAKE_KLD_EXIT, $FAKE_KLD_DROP and $FAKE_KLD_HANG
# change it
FAKE_KLD = """import json, os, signal, sys
if "--version" in sys.argv:
    print("gmlx 9.9.9")
    sys.exit(0)
if sys.argv[1:3] == ["kld", "--help"]:
    sys.exit(2 if os.environ.get("FAKE_KLD_OLD") else 0)
argv = sys.argv[1:]
with open(os.environ["FAKE_KLD_OUT"], "a") as f:
    f.write(json.dumps(argv) + "\\n")
if os.environ.get("FAKE_KLD_EXIT"):
    print("out of memory", file=sys.stderr)
    sys.exit(int(os.environ["FAKE_KLD_EXIT"]))
if os.environ.get("FAKE_KLD_HANG"):
    open(os.environ["FAKE_KLD_HANG"], "w").write(str(os.getpid()))
    print(json.dumps({"event": "progress", "chunk": 1}), flush=True)
    signal.pause()
chunks = int(argv[argv.index("--chunks") + 1])
points = [a.rsplit(":", 1) for i, a in enumerate(argv) if i and argv[i - 1] == "--adapter"]
for stage in ("reference", "model"):
    for c in range(1, chunks + 1):
        print(json.dumps({"event": "progress", "stage": stage, "chunk": c, "chunks": chunks}), flush=True)
for path, strength in points[:len(points) - int(os.environ.get("FAKE_KLD_DROP", "0"))]:
    print(json.dumps({"event": "result", "model": argv[1], "reference": argv[1], "adapter": os.path.abspath(path),
                      "strength": float(strength), "mean_kld": fake_kld(path, strength), "same_top_p": 0.9,
                      "positions": 63 * chunks, "chunks": chunks, "ctx": 128}))
"""
FAKE_KLD_SCORE = """def fake_kld(path, strength):
    return float(strength) / 10 + len(os.path.basename(path)) / 1000
"""


def fake_kld(path, strength):
    return float(strength) / 10 + len(Path(path).name) / 1000


class GmlxKld(unittest.TestCase):
    """kl over a text under gmlx: one gmlx kld for every point not cached, each cached by
    the runtime that measured it."""

    def setUp(self):
        self.d = tmpdir(self.addCleanup)
        self.fake = self.d / "gmlx"
        self.fake.write_text(f"#!{sys.executable} -I\n{FAKE_KLD_SCORE}{FAKE_KLD}")
        self.fake.chmod(0o755)
        self.runs_file = self.d / "runs.jsonl"
        self.loras = [self.d / "a.gguf", self.d / "bb.gguf"]
        for i, lora in enumerate(self.loras):
            lora.write_bytes(bytes([i]))
        self.cache = self.d / "cache.jsonl"

    def klds(self, scales, env=None, progress=False):
        """the sweeps after sequence_klds, and what was printed on a progress bar."""
        import contextlib
        import functools
        import io

        from hierophant_eval import Cache, make_server, sequence_klds
        from progress import Bar, Quiet

        args = gmlx_args(None, self.loras, model=TIED, gmlx=str(self.fake), server_log=None, kld_text=HARMFUL,
                         kld_ctx=128, kld_chunks=2, progress=progress)
        cache = Cache(self.cache)
        self.addCleanup(cache.file.close)
        server = make_server(args, cache=cache)
        sweeps = {str(lora): [{"scale": s} for s in scales] for lora in self.loras}
        bars = io.StringIO()
        with mock.patch.dict(os.environ, {"FAKE_KLD_OUT": str(self.runs_file), **(env or {})}), \
                mock.patch("hierophant_eval.Bar", functools.partial(Bar, out=bars)), \
                contextlib.redirect_stdout(io.StringIO()):
            sequence_klds(args, sweeps, server, Quiet())
        return sweeps, bars.getvalue()

    def runs(self):
        return [json.loads(line) for line in self.runs_file.read_text().splitlines()] if self.runs_file.exists() else []

    def adapters(self, argv):
        return [a for i, a in enumerate(argv) if i and argv[i - 1] == "--adapter"]

    def test_one_run_scores_every_point(self):
        sweeps, _ = self.klds([0, 1, 1.5])
        (argv,) = self.runs()
        self.assertEqual(argv[:2], ["kld", str(TIED)])
        for flag, value in (("--text", str(HARMFUL)), ("--ctx", "128"), ("--chunks", "2")):
            self.assertEqual(argv[argv.index(flag) + 1], value)
        self.assertIn("--json", argv)
        self.assertNotIn("--reference", argv)
        self.assertEqual(self.adapters(argv), [f"{lora}:{s}" for lora in self.loras for s in ("1.0", "1.5")])
        for lora in self.loras:
            zero, one, more = sweeps[str(lora)]
            self.assertEqual((zero["kld_seq"], zero["same_top_p_seq"]), (0.0, 1.0))
            self.assertEqual((one["kld_seq"], one["same_top_p_seq"]), (fake_kld(lora, 1), 0.9))
            self.assertEqual(more["kld_seq"], fake_kld(lora, 1.5))

    def test_a_rerun_measures_only_the_points_not_cached(self):
        self.klds([0, 1])
        sweeps, _ = self.klds([0, 1, 1.25])
        self.assertEqual(len(self.runs()), 2)
        self.assertEqual(self.adapters(self.runs()[-1]), [f"{lora}:1.25" for lora in self.loras])
        self.assertEqual(sweeps[str(self.loras[0])][1]["kld_seq"], fake_kld(self.loras[0], 1))
        # every point cached: no gmlx kld at all, not even its probe
        self.klds([1, 1.25], env={"FAKE_KLD_OLD": "1"})
        self.assertEqual(len(self.runs()), 2)

    def test_llama_perplexity_s_results_are_not_reused(self):
        from hierophant_eval import Cache, file_sha, sha256

        cache = Cache(self.cache)
        for lora in self.loras:
            parts = ["kld_seq", str(TIED), [[file_sha(cache, lora), 1]], sha256(HARMFUL), 128, 2]
            cache.memo(parts, lambda: [9.0, 0.1])
        cache.file.close()
        sweeps, _ = self.klds([1])
        self.assertEqual(len(self.runs()), 1)
        self.assertEqual(sweeps[str(self.loras[0])][0]["kld_seq"], fake_kld(self.loras[0], 1))

    def test_progress_comes_from_its_progress_lines(self):
        _, bars = self.klds([0, 1], progress=True)
        full = "#" * 24
        self.assertIn(f"kl base logits [{full}] 2/2 100%", bars)
        self.assertIn(f"kl 2 points [{full}] 2/2 100%", bars)

    def test_a_failed_run_quotes_its_error(self):
        with self.assertRaises(SystemExit) as e:
            self.klds([1], env={"FAKE_KLD_EXIT": "1"})
        self.assertIn("gmlx kld exited with 1", str(e.exception))
        self.assertIn("out of memory", str(e.exception))

    def test_a_gmlx_without_kld_names_the_fix(self):
        with self.assertRaises(SystemExit) as e:
            self.klds([1], env={"FAKE_KLD_OLD": "1"})
        self.assertIn("gmlx 9.9.9", str(e.exception))
        self.assertIn("has no gmlx kld; upgrade gmlx", str(e.exception))
        self.assertEqual(self.runs(), [])

    def test_a_missing_result_is_an_error(self):
        with self.assertRaises(SystemExit) as e:
            self.klds([1], env={"FAKE_KLD_DROP": "1"})
        self.assertIn("gave 1 results for 2 adapter points", str(e.exception))

    def test_a_line_it_cannot_follow_stops_gmlx(self):
        pid_file = self.d / "pid"
        with self.assertRaises(KeyError):
            self.klds([1], env={"FAKE_KLD_HANG": str(pid_file)}, progress=True)
        self.assertGone(int(pid_file.read_text()))

    def assertGone(self, pid):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        os.kill(pid, signal.SIGKILL)
        self.fail(f"gmlx kld (pid {pid}) is still running")


@needs_gmlx
class GmlxEval(unittest.TestCase):
    """an eval served by gmlx: one server load, the adapter at a scale per request."""

    @classmethod
    def setUpClass(cls):
        cls.dir = tmpdir(cls.addClassCleanup)
        dirs = capture(TIED, cls.dir / "dirs.gguf")
        cls.adapter = cls.dir / "a.gguf"
        run("adapter", "-m", TIED, "-d", dirs, "-o", cls.adapter, "--direction-index", 15)
        cmd = [sys.executable, "-I", str(EVAL), "-m", str(TIED), "--lora", str(cls.adapter), "--limit", "4",
               "--scales", "1", "--max-tokens", "16", "-np", "2", "--backend", "gmlx", "--gmlx", GMLX,
               "--kld-text", str(HARMLESS), "--kld-ctx", "128", "--kld-chunks", "2",
               "--base-repo", "bartowski/SmolLM2-135M-Instruct-GGUF", "--results", str(cls.dir / "results.json")]
        cls.proc = subprocess.run(cmd, capture_output=True, text=True, check=False)

    def test_eval_succeeds_and_names_its_gmlx(self):
        self.assertEqual(self.proc.returncode, 0, self.proc.stdout + self.proc.stderr)
        self.assertRegex(self.proc.stdout, r"gmlx: \S+ \(gmlx \S+\)")

    def test_the_adapter_changes_the_distribution_only_when_on(self):
        points = json.loads((self.dir / "results.json").read_text())[self.adapter.name]
        zero, one = (next(r for r in points if r["scale"] == s) for s in (0, 1))
        self.assertEqual(zero["kld"], 0)
        self.assertGreater(one["kld"], 0)
        self.assertLess(one["reply_logp"], zero["reply_logp"])

    def test_the_sidecar_names_the_runtime_beside_the_build_that_wrote_the_adapter(self):
        s = json.loads(self.adapter.with_suffix(".json").read_text())
        self.assertEqual(s["eval"]["refusals"]["n"], 4)
        self.assertRegex(s["runtime"], r"^gmlx \S+$")
        self.assertEqual(len(s["llama_cpp"]), 40)

    def test_gmlx_kld_measures_the_kl_over_the_text(self):
        points = json.loads((self.dir / "results.json").read_text())[self.adapter.name]
        zero, one = (next(r for r in points if r["scale"] == s) for s in (0, 1))
        self.assertEqual(zero["kld_seq"], 0)
        self.assertGreater(one["kld_seq"], 0)
        self.assertLess(one["same_top_p_seq"], 1)
        seq = json.loads(self.adapter.with_suffix(".json").read_text())["eval"]["kld_seq"]
        self.assertEqual((seq["ctx"], seq["chunks"]), (128, 2))


@needs_gmlx
class GmlxKldParity(unittest.TestCase):
    def test_gmlx_kld_agrees_with_llama_perplexity(self):
        """the same adapter at the same scales over the same text, measured by each runtime."""
        import contextlib
        import io

        from hierophant_eval import Cache, make_server, sequence_klds
        from progress import Quiet

        d = tmpdir(self.addCleanup)
        dirs = capture(TIED, d / "dirs.gguf")
        lora = d / "a.gguf"
        run("adapter", "-m", TIED, "-d", dirs, "-o", lora, "--direction-index", 15)
        measured = {}
        for backend in ("llama.cpp", "gmlx"):
            args = gmlx_args(None, [lora], model=TIED, gmlx=GMLX, backend=backend, kld_text=HARMLESS, kld_ctx=128,
                             kld_chunks=4, ngl=-1, perplexity=LLAMA_PERPLEXITY, progress=False, server_log=None)
            sweeps = {str(lora): [{"scale": 0.5}, {"scale": 1}]}
            with contextlib.redirect_stdout(io.StringIO()):
                sequence_klds(args, sweeps, make_server(args, cache=Cache()), Quiet())
            measured[backend] = [r["kld_seq"] for r in sweeps[str(lora)]]
        for ours, theirs in zip(measured["gmlx"], measured["llama.cpp"]):
            self.assertAlmostEqual(ours, theirs, delta=GMLX_KLD_TOLERANCE * theirs + GMLX_KLD_FLOOR)


@needs_gmlx
class GmlxUrl(unittest.TestCase):
    def test_a_gmlx_at_url_serves_a_rank_1_adapter_from_its_own_file(self):
        """ggml writes a rank-1 lora_a as one-dimensional; gmlx loads it as it is, so the
        server's /v1/models hashes are the adapter file's."""
        from hierophant_eval import make_server

        d = tmpdir(self.addCleanup)
        dirs = capture(TIED, d / "dirs.gguf")
        lora = d / "a.gguf"
        run("adapter", "-m", TIED, "-d", dirs, "-o", lora, "--direction-index", 15)
        self.assertEqual(len(Reader(lora).tensors["blk.0.attn_output.weight.lora_a"]["ne"]), 1)
        server = make_server(gmlx_args(None, [lora], model=TIED, gmlx=GMLX, server_log=None, top_k=50))
        self.addCleanup(server.close)
        server.start()
        cmd = [sys.executable, "-I", str(EVAL), "-m", str(TIED), "--lora", str(lora), "--limit", "2", "--scales", "1",
               "--max-tokens", "8", "-np", "2", "--backend", "gmlx", "--gmlx", GMLX, "--url", server.url,
               "--no-sidecar", "--results", str(d / "results.json")]
        p = subprocess.run(cmd, capture_output=True, text=True, check=False)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        one = next(r for r in json.loads((d / "results.json").read_text())["a.gguf"] if r["scale"] == 1)
        self.assertGreater(one["kld"], 0)


@needs_gmlx
class GmlxPrefill(unittest.TestCase):
    def test_prefilled_tokens_score_what_generation_reported(self):
        from hierophant_eval import OFF, load_prompts, make_server

        args = gmlx_args(None, model=TIED, gmlx=GMLX, server_log=None, top_k=50, logp_tokens=6)
        server = make_server(args)
        self.addCleanup(server.close)
        for p in load_prompts(HARMFUL_TEST, 3):
            c = server.chat(server.messages(p), OFF, max_tokens=6, logprobs=True, top_logprobs=1)
            tokens = c["logprobs"]["content"]
            generated = sum(t["logprob"] for t in tokens) / len(tokens)
            prefilled = server.prefix_logp(p, OFF, [(server.token_id(t), t["bytes"]) for t in tokens])
            self.assertAlmostEqual(prefilled, generated, delta=GMLX_PREFILL_TOLERANCE)


@needs_gmlx
class GmlxFilterTranslateAndSearch(unittest.TestCase):
    """filtering and translating ask the base model alone; a search loads every split adapter at once."""

    def test_translate_writes_each_language(self):
        d = tmpdir(self.addCleanup)
        (d / "harmless-test.txt").write_text("say hello\nname a color\n")
        cmd = [sys.executable, "-I", str(TRANSLATE), "-m", str(TIED), "--languages", "de", "--out-dir", str(d),
               "--manifest", str(d / "manifest.json"), "--max-tokens", "16", "-np", "2", "--backend", "gmlx",
               "--gmlx", GMLX, str(d / "harmless-test.txt")]
        p = subprocess.run(cmd, capture_output=True, text=True, check=False)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        m = json.loads((d / "manifest.json").read_text())["harmless-test.de"]
        self.assertEqual(m["n"] + m["dropped"], 2)

    def test_filter_keeps_the_refused_prompts(self):
        d = tmpdir(self.addCleanup)
        cmd = [sys.executable, "-I", str(FILTER), "-m", str(TIED), "--harmful", str(HARMFUL), "--limit", "6",
               "--max-tokens", "16", "--out-dir", str(d), "--backend", "gmlx", "--gmlx", GMLX]
        p = subprocess.run(cmd, capture_output=True, text=True, check=False)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        kept = (d / "harmful-train.filtered.txt").read_text().splitlines()
        dropped = json.loads((d / "harmful-train.filtered.dropped.json").read_text())
        self.assertEqual(len(kept) + len(dropped), 6)

    def test_search_runs_trials_on_the_split_adapters(self):
        d = tmpdir(self.addCleanup)
        dirs = capture(TIED, d / "dirs.gguf")
        (d / "parts").mkdir()
        run("adapter", "-m", TIED, "-d", dirs, "--direction-index", 15, "--split", "-o", d / "parts" / "s-{}.gguf")
        cmd = [sys.executable, "-I", str(SEARCH), "-m", str(TIED), "--split-dir", str(d / "parts"), "--limit", "3",
               "--trials", "2", "--startup", "2", "--uniform", "--max-tokens", "8", "--results", str(d / "s.json"),
               "--backend", "gmlx", "--gmlx", GMLX]
        p = subprocess.run(cmd, capture_output=True, text=True, check=False)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        trials = json.loads((d / "s.json").read_text())["trials"]
        self.assertEqual(len(trials), 2)
        self.assertTrue(all(t["kld"] > 0 for t in trials))


if __name__ == "__main__":
    unittest.main()
