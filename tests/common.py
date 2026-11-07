"""shared paths and helpers for the end-to-end tests."""

import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from gguf_lite import Reader

BIN = ROOT / "build" / "bin"
HIEROPHANT = BIN / "hierophant"
LLAMA_SERVER = BIN / "llama-server"
LLAMA_PERPLEXITY = BIN / "llama-perplexity"
DATA = ROOT / "data"
MOE = ROOT / "models" / "stories15M_MOE-F16.gguf"
MOE_Q8 = ROOT / "models" / "stories15M_MOE-Q8_0.gguf"
FOREIGN_LORA = ROOT / "models" / "moe_shakespeare15M.gguf"
TIED = ROOT / "models" / "SmolLM2-135M-Instruct-Q8_0.gguf"
TIED_Q4 = ROOT / "models" / "SmolLM2-135M-Instruct-Q4_K_M.gguf"
HARMFUL = DATA / "harmful-train.txt"
HARMLESS = DATA / "harmless-train.txt"
N_PROMPTS = 8

# the tests that serve a model run on llama-server, or with HIEROPHANT_BACKEND=gmlx on gmlx serve:
# the gmlx on PATH, or the command HIEROPHANT_GMLX names. without a gmlx, they skip.
BACKEND = os.environ.get("HIEROPHANT_BACKEND") or "llama.cpp"
if BACKEND not in ("llama.cpp", "gmlx"):
    raise SystemExit(f"HIEROPHANT_BACKEND is {BACKEND!r}, not llama.cpp or gmlx")
ON_GMLX = BACKEND == "gmlx"
GMLX = (os.environ.get("HIEROPHANT_GMLX") or shutil.which("gmlx") or "") if ON_GMLX else ""
NO_GMLX = "no gmlx on PATH: install gmlx, or set HIEROPHANT_GMLX to one"
served = unittest.skipIf(ON_GMLX and not GMLX, NO_GMLX)
needs_gmlx = unittest.skipUnless(GMLX, NO_GMLX if ON_GMLX else "runs with HIEROPHANT_BACKEND=gmlx")
# the model of the tests that judge replies: the stories15M models have no chat template, so gmlx
# serve renders their prompts its own way and does not continue a reply for reply_logp
REPLY_MODEL = TIED if ON_GMLX else MOE


def raw(cmd):
    """subprocess.run with its output decoded but untranslated: text mode would turn a
    progress bar's carriage returns into newlines."""
    p = subprocess.run(list(map(str, cmd)), capture_output=True, check=False)
    return subprocess.CompletedProcess(p.args, p.returncode, p.stdout.decode(), p.stderr.decode())


def backend():
    """the options that serve a script's model on the backend under test."""
    return ["--backend", "gmlx", "--gmlx", GMLX] if ON_GMLX else ["--server", str(LLAMA_SERVER)]


# a gmlx that only says which it is: a finished run needs its version for the cache keys
VERSION_ONLY = """#!/bin/sh
[ "$1" = --version ] && exec {gmlx} --version
echo "this gmlx only answers --version" >&2
exit 1
"""


def offline(add_cleanup):
    """the options of a rerun that must need no server and no kl run: a missing llama-server
    and llama-perplexity, or under gmlx a gmlx that answers only --version."""
    if not ON_GMLX:
        return ["--server", "/nonexistent/llama-server", "--perplexity", "/nonexistent/llama-perplexity"]
    stub = tmpdir(add_cleanup) / "gmlx"
    stub.write_text(VERSION_ONLY.format(gmlx=shlex.quote(shutil.which(GMLX) or GMLX)))
    stub.chmod(0o755)
    return ["--backend", "gmlx", "--gmlx", str(stub)]


def run(*args):
    """run hierophant, returning stdout+stderr; fails the test on a non-zero exit."""
    p = raw([HIEROPHANT, *args])
    if p.returncode != 0:
        raise AssertionError(f"hierophant {' '.join(map(str, args))} exited {p.returncode}:\n{p.stdout}{p.stderr}")
    return p.stdout + p.stderr


def tmpdir(add_cleanup):
    """a scratch directory removed by a test's addCleanup or addClassCleanup."""
    d = tempfile.TemporaryDirectory(prefix="hierophant-")
    add_cleanup(d.cleanup)
    return Path(d.name)


def fake_openai(add_cleanup, reply):
    """an openai-compatible chat endpoint answering reply(request body), which is
    the content, a whole choice ({"message": ..., "finish_reason": ...}) or an http
    error status. returns its base url and the list of request bodies it received.

    llama-server's /apply-template and /completion are faked on top of it: the template
    is the messages as json, and a completion of a prompt that starts with it is answered
    as a chat of those messages would be, with the prompt's token ids after the template
    in the body's "ids"."""
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(body)
            if self.path == "/apply-template":
                return self.send(200, {"prompt": json.dumps(body["messages"])})
            if self.path == "/completion":
                template, *ids = body["prompt"] if isinstance(body["prompt"], list) else [body["prompt"]]
                body = {**body, "messages": json.loads(template), "ids": ids, "max_tokens": body["n_predict"],
                        "logprobs": True, "top_logprobs": body["n_probs"]}
            r = reply(body)
            status = r if isinstance(r, int) else 200
            choice = {"finish_reason": "stop", **r} if isinstance(r, dict) else \
                {"message": {"content": r}, "finish_reason": "stop"}
            if isinstance(r, int):
                return self.send(status, {"error": {"code": status}})
            if self.path == "/completion":
                probs = (choice.get("logprobs") or {}).get("content")
                return self.send(200, {"content": choice["message"]["content"],
                                       **({"completion_probabilities": probs} if probs else {})})
            return self.send(200, {"choices": [choice]})

        def send(self, status, response):
            out = json.dumps(response).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    # cleanups run last first: stop serving, then close the listening socket
    add_cleanup(server.server_close)
    add_cleanup(server.shutdown)
    return f"http://127.0.0.1:{server.server_port}", requests


def capture(model, out, *extra):
    run("capture", "-m", model, "--harmful", HARMFUL, "--harmless", HARMLESS,
        "--limit", N_PROMPTS, "-t", 4, "-o", out, *extra)
    return out


def layer_means(path, name):
    r = Reader(path)
    n_embd, n_layer = r.tensors[name]["ne"]
    flat = r.tensor(name)
    return [flat[i * n_embd:(i + 1) * n_embd] for i in range(n_layer)]


def dot(u, v):
    return sum(x * y for x, y in zip(u, v))


def unit(v):
    n = math.sqrt(dot(v, v))
    return [x / n for x in v]


def adapter_direction(path, site="blk.0.attn_output.weight"):
    """the unit direction an adapter removes at a site, read from its B = -w r."""
    r = Reader(path)
    ne = r.tensors[site + ".lora_b"]["ne"]
    b = r.tensor(site + ".lora_b")[:ne[1]]
    return unit([-x for x in b]), math.sqrt(dot(b, b))


def lora_columns(path, site):
    """the k columns of a site's B = -w Q (first expert), as lists of n_embd floats."""
    r = Reader(path)
    k, n_embd = (r.tensors[site + ".lora_b"]["ne"] + [1])[:2]
    b = r.tensor(site + ".lora_b")
    return [[b[i * k + d] for i in range(n_embd)] for d in range(k)]


def refusal_direction(path, layer):
    h, b = layer_means(path, "harmful_mean"), layer_means(path, "harmless_mean")
    return unit([x - y for x, y in zip(h[layer], b[layer])])
