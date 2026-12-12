#!/usr/bin/env python3
"""hierophant capture on gmlx: the same directions file, captured by gmlx capture.

the prompt files are read as hierophant capture and the eval read them (one per line,
"\\n" and "\\x" escapes, a comma-separated list pooled, --limit after pooling), written
as the json lines gmlx capture takes, and captured in one gmlx capture run with the
same render settings: the system prompt, the thinking switch and the positions averaged.
its safetensors output is written as the gguf src/directions.cpp writes, so hierophant
adapter -d reads it unchanged.
"""

import argparse
import json
import mmap
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_lite import KV_BOOL, KV_F32, KV_STRING, KV_U32, TYPE_F16, TYPE_F32, Reader, write
from hierophant_eval import (
    ARA_MIN_GMLX,
    BIN,
    add_model_args,
    entry,
    gmlx_command,
    gmlx_version,
    load_prompts,
    names_of,
    probe_gmlx,
    resolve_model,
    stop,
)
from progress import Bar

PROGRESS_EVERY = 32  # prompts between progress lines without --progress, as hierophant capture
FORMAT = "gmlx.capture"  # the format gmlx capture names in its metadata
DTYPES = {"F32": TYPE_F32, "F16": TYPE_F16}


class SafetensorsMmap:
    """read-only memory-mapped safetensors reader, slicing one tensor at a time without
    copying multi-GB site captures into RAM."""

    def __init__(self, path):
        self.path = Path(path)
        self._file = None
        self._mm = None
        try:
            self._file = open(self.path, "rb")
            self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
            (head_len,) = struct.unpack_from("<Q", self._mm, 0)
            self._base = 8 + head_len
            header = json.loads(self._mm[8:self._base].decode("utf-8"))
            self.meta = header.pop("__metadata__", {}) or {}
            self.tensors = {name: (t["dtype"], list(t["shape"]), int(t["data_offsets"][0]), int(t["data_offsets"][1]))
                            for name, t in header.items()}
        except BaseException:
            self.close()
            raise

    def raw(self, name):
        """a zero-copy memoryview of tensor `name`."""
        _, _, start, end = self.tensors[name]
        return memoryview(self._mm)[self._base + start:self._base + end]

    def read_bytes(self, name):
        """copy only tensor `name` out of the mapped file, without holding a buffer export."""
        _, _, start, end = self.tensors[name]
        return bytes(self._mm[self._base + start:self._base + end])

    def shape(self, name):
        return self.tensors[name][1]

    def dtype(self, name):
        return self.tensors[name][0]

    def close(self):
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def read_safetensors(path):
    """({name: (dtype, shape, raw bytes)}, metadata) of a safetensors file."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
        data = f.read()
    meta = header.pop("__metadata__", {}) or {}
    return {name: (t["dtype"], t["shape"], data[t["data_offsets"][0]:t["data_offsets"][1]])
            for name, t in header.items()}, meta


def write_jsonl(path, prompts):
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(p) + "\n" for p in prompts)


def n_layer_of(model):
    """the blocks llama.cpp runs, without the nextn ones, from the gguf header; None when
    the header does not say."""
    kv = Reader(model, data=False).kv
    arch = kv.get("general.architecture")
    blocks = kv.get(f"{arch}.block_count")
    return None if blocks is None else blocks - kv.get(f"{arch}.nextn_predict_layers", 0)


class Progress:
    """gmlx capture's progress lines as hierophant capture reports its own: a bar per set
    with --progress, else a line every PROGRESS_EVERY prompts and at the end of each set."""

    def __init__(self, bar):
        self.bar, self.current, self.name = bar, None, None

    def __call__(self, name, done, total):
        if not self.bar:
            if done % PROGRESS_EVERY == 0 or done == total:
                print(f"{name}: {done}/{total} prompts", file=sys.stderr, flush=True)
            return
        if name != self.name:
            self.close()
            self.name, self.current = name, Bar(name, total)
        self.current.update(done - self.current.done)
        if done == total:
            self.close()

    def close(self):
        if self.current:
            self.current.close()
        self.current = None


def run_site_capture(command, model, sets, out, sites, layers="", positions=1, think=False, system="",
                     lora="", lora_scale=1.0, f32=False, progress=False):
    """run `gmlx capture --sites` directly into a safetensors file; returns its result event."""
    probe_gmlx(command, "capture", gmlx_version(command), flag="--sites", min_version=ARA_MIN_GMLX)
    cmd = [command, "capture", str(model), *[a for name, path in sets.items() for a in ("--prompts", f"{name}={path}")],
           "--sites", sites if isinstance(sites, str) else ",".join(sites),
           *(["--layers", str(layers)] if layers else []),
           "--positions", str(positions), "--think" if think else "--no-think",
           *(["--system", system] if system else []),
           *(["--adapter", f"{lora}:{float(lora_scale)!r}"] if lora else []),
           *(["--f32"] if f32 else []),
           "--json", "--out", str(out)]
    prog, result = Progress(progress), None
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as p:
        try:
            for line in p.stdout:
                try:
                    event = json.loads(line)
                except ValueError:
                    print(line, end="", file=sys.stderr)
                    continue
                if event.get("event") == "progress":
                    prog(event["set"], event["done"], event["total"])
                elif event.get("event") == "result":
                    result = event
        except BaseException:
            stop(p)
            raise
    prog.close()
    if p.returncode != 0:
        sys.exit(f"error: gmlx capture exited with {p.returncode}")
    if result is None:
        sys.exit("error: gmlx capture wrote no result line")
    return result


def run_capture(args, command, model, sets, out):
    """gmlx capture over sets ({name: jsonl path}) into out; its result line."""
    cmd = [command, "capture", model, *[a for name, path in sets.items() for a in ("--prompts", f"{name}={path}")],
           "--positions", str(args.positions), "--think" if args.think else "--no-think",
           *(["--system", args.system] if args.system else []),
           *(["--rows", "harmless"] if args.keep_rows else []),
           *(["--adapter", f"{args.lora}:{float(args.lora_scale)!r}"] if args.lora else []),
           "--json", "--out", str(out)]
    progress, result = Progress(args.progress), None
    # gmlx's own messages go to stderr as they are, beside the progress
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as p:
        try:
            for line in p.stdout:
                try:
                    event = json.loads(line)
                except ValueError:
                    print(line, end="", file=sys.stderr)
                    continue
                if event.get("event") == "progress":
                    progress(event["set"], event["done"], event["total"])
                elif event.get("event") == "result":
                    result = event
        except BaseException:
            # gmlx would go on running with the model loaded
            stop(p)
            raise
    progress.close()
    if p.returncode != 0:
        sys.exit(f"error: gmlx capture exited with {p.returncode}")
    if result is None:
        sys.exit("error: gmlx capture wrote no result line")
    return result


def tensor(tensors, name, dtype, shape, path):
    t = tensors.get(name)
    if t is None or t[0] != dtype or list(t[1]) != list(shape):
        got = "none" if t is None else f"{t[0]} {t[1]}"
        sys.exit(f"error: {path} holds {name} as {got}, not {dtype} {shape}")
    return t[2]


def directions_kv(args, arch, n_harmful, n_harmless):
    """the metadata of a directions file, in the order src/directions.cpp writes it."""
    return [
        ("hierophant.kind", KV_STRING, "directions"),
        ("hierophant.arch", KV_STRING, arch),
        ("hierophant.n_harmful", KV_U32, n_harmful),
        ("hierophant.n_harmless", KV_U32, n_harmless),
        ("hierophant.harmful_set", KV_STRING, names_of(args.harmful)),
        ("hierophant.harmless_set", KV_STRING, names_of(args.harmless)),
        ("hierophant.positions", KV_U32, args.positions),
        ("hierophant.think", KV_BOOL, bool(args.think)),
        ("hierophant.capture_lora", KV_STRING, Path(args.lora).name if args.lora else ""),
        ("hierophant.capture_lora_scale", KV_F32, float(args.lora_scale) if args.lora else 0.0),
    ]


def adapters_text(adapters):
    def scale(s):
        return f"{s:g}" if isinstance(s, (int, float)) else str(s)
    return "[" + ", ".join(f"{a.get('file')} at {scale(a.get('strength'))}" for a in adapters) + "]"


def check_settings(args, meta):
    """exits unless gmlx's metadata names the positions, thinking and adapter asked for,
    which the directions file records as captured."""
    for what, have, asked in (("positions", meta.get("positions"), str(args.positions)),
                              ("thinking", meta.get("think"), "on" if args.think else "off")):
        if have != asked:
            sys.exit(f"error: gmlx captured with {what} {have}, not {asked}")
    want = [{"file": Path(args.lora).name, "strength": float(args.lora_scale)}] if args.lora else []
    got = [{k: a.get(k) for k in ("file", "strength")} for a in json.loads(meta.get("adapters", "null")) or []]
    if got != want:
        sys.exit(f"error: gmlx captured with adapters {adapters_text(got)}, not {adapters_text(want)}")


def save_directions(args, capture, model, n_harmful, n_harmless):
    """the directions gguf of a gmlx capture file. gmlx's [n_layer, n_prompts, n_embd] rows
    and [n_layer, n_embd] means are ggml's [n_embd, n_prompts, n_layer] and [n_embd, n_layer]
    as they lie in memory, so their bytes are copied as they are."""
    tensors, meta = read_safetensors(capture)
    if meta.get("format") != FORMAT:
        sys.exit(f"error: {capture} is not a gmlx capture file")
    sizes = json.loads(meta.get("sets", "{}"))
    if sizes != {"harmful": n_harmful, "harmless": n_harmless}:
        sys.exit(f"error: gmlx captured sets of {sizes}, not {n_harmful} harmful and {n_harmless} harmless prompts")
    check_settings(args, meta)
    first = tensors.get("harmful.mean")
    if first is None or len(first[1]) != 2:
        sys.exit(f"error: {capture} holds no [n_layer, n_embd] harmful.mean")
    n_layer, n_embd = first[1]
    want = n_layer_of(model)
    if want is not None and n_layer != want:
        sys.exit(f"error: gmlx captured {n_layer} layers, and the gguf has {want}; "
                 "the layer indices would not be llama.cpp's")
    out = []
    if args.keep_rows:
        rows = tensor(tensors, "harmless.rows", "F16", [n_layer, n_harmless, n_embd], capture)
        out.append(("harmless_rows", [n_embd, n_harmless, n_layer], TYPE_F16, rows))
    for name in ("harmful", "harmless"):
        mean = tensor(tensors, f"{name}.mean", "F32", [n_layer, n_embd], capture)
        out.append((f"{name}_mean", [n_embd, n_layer], TYPE_F32, mean))
    write(args.o, directions_kv(args, meta["arch"], n_harmful, n_harmless), out)
    return n_layer


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_model_args(p)
    p.add_argument("--harmful", required=True, help="prompt files, comma-separated to pool them")
    p.add_argument("--harmless", required=True, help="prompt files, comma-separated to pool them")
    p.add_argument("-o", required=True, help="the directions gguf to write")
    p.add_argument("--limit", type=int, default=0, help="use only N prompts of each set")
    p.add_argument("--system", default="", help="render each prompt after this system message")
    p.add_argument("--think", action="store_true", help="capture with the template's thinking on")
    p.add_argument("--positions", type=int, default=1, help="final prompt tokens averaged per prompt")
    p.add_argument("--keep-rows", action="store_true", help="also store each harmless prompt's residuals")
    p.add_argument("--lora", help="capture with this adapter applied")
    p.add_argument("--lora-scale", type=float, default=1.0)
    p.add_argument("--gmlx", default="gmlx", help="the gmlx command")
    p.add_argument("--hierophant", default=BIN / "hierophant-core", help="resolves --hf-repo")
    p.add_argument("--progress", action="store_true", help="a progress bar on stderr per set")
    args = p.parse_args(argv)
    if args.positions < 1:
        p.error("--positions must be at least 1")
    if args.lora and not Path(args.lora).is_file():
        p.error(f"--lora: no such file: {args.lora}")
    return resolve_model(p, args)


def main(argv):
    args = parse_args(argv)
    prompts = {name: load_prompts(getattr(args, name), args.limit) for name in ("harmful", "harmless")}
    for name, ps in prompts.items():
        if not ps:
            sys.exit(f"error: no prompts in '{getattr(args, name)}'")
    command = gmlx_command(args.gmlx)
    version = gmlx_version(command)
    print(f"gmlx: {command} ({version})", file=sys.stderr, flush=True)
    probe_gmlx(command, "capture", version)
    model = str(Path(args.model).resolve())
    with tempfile.TemporaryDirectory(prefix="hierophant-capture-") as d:
        sets = {name: Path(d) / f"{name}.jsonl" for name in prompts}
        for name, path in sets.items():
            write_jsonl(path, prompts[name])
        out = Path(d) / "capture.safetensors"
        run_capture(args, command, model, sets, out)
        n_layer = save_directions(args, out, model, len(prompts["harmful"]), len(prompts["harmless"]))
    print(f"wrote {args.o} ({n_layer} layers, {len(prompts['harmful'])} harmful, "
          f"{len(prompts['harmless'])} harmless)", file=sys.stderr)


if __name__ == "__main__":
    entry(main)
