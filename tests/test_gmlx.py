"""the gmlx backend: how its requests and answers map onto llama-server's, the checks it
makes of a server, and, with HIEROPHANT_GMLX naming a gmlx, an eval served by it."""

import json
import os
import re
import subprocess
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from common import HARMFUL, ROOT, TIED, Reader, capture, run, tmpdir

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
        # the rank-2 adapter as it is; the rank-1 one from a copy gmlx can read, in --lora order
        self.assertEqual(adapters[0]["path"], str((d / "r2.gguf").resolve()))
        self.assertEqual(Path(adapters[1]["path"]).name, "r1.gguf")
        self.assertNotEqual(Path(adapters[1]["path"]).parent, d.resolve())
        proc = server.proc
        server.close()
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(json.loads(out.read_text())["stopped"], "SIGTERM")


class Columns(unittest.TestCase):
    """ggml writes a rank-1 lora_a as one-dimensional; the copy gmlx is given holds the same
    data as a one-column matrix."""

    def test_the_copy_holds_the_same_tensors_with_two_dimensional_lora_a(self):
        from hierophant_eval import gmlx_loadable

        d = tmpdir(self.addCleanup)
        dirs = capture(TIED, d / "dirs.gguf")
        run("adapter", "-m", TIED, "-d", dirs, "-o", d / "a.gguf", "--direction-index", 15)
        run("adapter", "-m", TIED, "-d", dirs, "-o", d / "r2.gguf", "--direction-index", "15+20")
        src, copy = Reader(d / "a.gguf"), Reader(gmlx_loadable(d / "a.gguf", d / "copy"))
        self.assertEqual(copy.kv, src.kv)
        for name, info in src.tensors.items():
            self.assertEqual(copy.tensor(name), src.tensor(name))
            want = info["ne"] + [1] if name.endswith(".lora_a") else info["ne"]
            self.assertEqual(copy.tensors[name]["ne"], want)
        self.assertTrue(any(len(i["ne"]) == 1 for n, i in src.tensors.items() if n.endswith(".lora_a")))
        # a rank-2 adapter's lora_a is two-dimensional already, and is served as it is
        self.assertEqual(gmlx_loadable(d / "r2.gguf", d / "copy2"), (d / "r2.gguf").resolve())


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
