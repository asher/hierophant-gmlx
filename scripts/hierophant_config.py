"""configs/<org>--<repo>.toml and the machine's own config.toml: what a command line can leave out.

a model's config can be shared, so it is data about the model and its search and nothing
else: it can name no path, url or program. those only come from flags or the machine's file."""

import json
import math
import os
import re
import shlex
import shutil
import subprocess
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIGS = ROOT / "configs"
GGUF_SUFFIX = re.compile(r"-gguf$", re.IGNORECASE)  # a quant repo's name: <Model>-GGUF
RECIPE = re.compile(
    r"L(?P<index>\d+(?:\.\d+)?(?:[+~]\d+(?:\.\d+)?)*)"
    r"(?:-pcs(?P<pcs>\d+))?(?:-from(?P<start>\d+))?(?P<taper>-taper)?(?P<residual>-res)?$"
)
DIGITS = 4  # of a score in a config
WEIGHT_MATCH = 1e-6  # a config's weight is the sidecar's, printed with %g
# [search] keys a model's config may set, which are hierophant build's flags of those names
SEARCH_KEYS = ("beam", "first_pcs", "first_prompts", "indices", "max_candidates", "max_kld", "report_prompts",
               "think_budget", "think_effort", "think_prompts")
# [defaults] keys of the machine's file, and the flag each one sets
MACHINE_FLAGS = {"ngl": "-ngl", "parallel": "-np", "lazy_mode": "--lazy-mode", "judge": "--judge",
                 "progress": "--progress", "backend": "--backend", "gmlx": "--gmlx"}
PUBLISH_DEFAULTS = ("user", "upload")  # [defaults] keys only publish reads
# [sampling] keys a model's config may set for full-length final_check / serve / chat
SAMPLING_KEYS = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "repeat_penalty")
SAMPLING_CLI = {"temperature": "--temp", "top_p": "--top-p", "top_k": "--top-k", "min_p": "--min-p",
                "presence_penalty": "--presence-penalty", "repeat_penalty": "--repeat-penalty"}
CLI_TO_SAMPLING = {v: k for k, v in SAMPLING_CLI.items()}


class ConfigError(Exception):
    """a config that cannot be used, or a MODEL that names none."""


def configs_dir():
    return Path(os.environ.get("HIEROPHANT_CONFIGS") or CONFIGS)


def load_configs(directory=None):
    """{file stem: config} of every model config."""
    return {p.stem: tomllib.loads(p.read_text()) for p in sorted(Path(directory or configs_dir()).glob("*.toml"))}


def machine_path():
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "hierophant" / "config.toml"


def load_machine(path=None):
    """the machine's file, or nothing where it has none."""
    path = Path(path or machine_path())
    return tomllib.loads(path.read_text()) if path.exists() else {}


def config_of_repo(repo, configs):
    """the stem of the config of a hub repo, or None."""
    return next((stem for stem, c in configs.items() if c["model"]["repo"] == repo), None)


def quant_of(stem, config, quant):
    """the quant to use: the one asked for, else the config's only one."""
    known = list(config.get("quant", {}))
    if quant:
        return quant
    if len(known) != 1:
        raise ConfigError(f"{stem} needs --quant: it knows {', '.join(known) or 'no quant yet'}")
    return known[0]


def resolve(model, quant, configs):
    """(flags naming the base, its config or None) for a command line's MODEL: a .gguf
    file or a hub repo REPO[:QUANT]."""
    if model.endswith(".gguf") or Path(model).exists():
        return ["-m", model], None
    if "/" not in model:
        raise ConfigError(f"MODEL must be a .gguf file or REPO[:QUANT], got {model}")
    repo, _, tag = model.partition(":")
    stem = config_of_repo(repo, configs)
    tag = quant or tag
    if stem:
        return ["--hf-repo", f"{repo}:{quant_of(stem, configs[stem], tag)}"], configs[stem]
    return ["--hf-repo", f"{repo}:{tag}" if tag else repo], None


def flag(name, value):
    return [name, str(value)]


def machine_flags(machine):
    """the flags of the machine's [defaults]."""
    defaults = machine.get("defaults", {})
    unknown = sorted(set(defaults) - {*MACHINE_FLAGS, *PUBLISH_DEFAULTS})
    if unknown:
        raise ConfigError(f"unknown [defaults] keys: {', '.join(unknown)}")
    out = []
    for k, name in MACHINE_FLAGS.items():
        if k in defaults and defaults[k] is not False:
            out += [name] if defaults[k] is True else flag(name, defaults[k])
    return out


def publish_flags(machine):
    """the flags of the [defaults] only publish reads. upload must be exactly true, since it
    makes a plain publish public."""
    defaults = machine.get("defaults", {})
    user = defaults.get("user")
    return [*(["--user", user] if user else []), *(["--upload"] if defaults.get("upload") is True else [])]


def search_flags(config):
    """the flags of a model's [search]."""
    search = (config or {}).get("search", {})
    unknown = sorted(set(search) - set(SEARCH_KEYS))
    if unknown:
        raise ConfigError(f"unknown [search] keys: {', '.join(unknown)}")
    return [x for k, v in search.items() for x in flag("--" + k.replace("_", "-"), v)]


def sampling_of(config):
    """validated [sampling] table from a model's config, or {}."""
    s = (config or {}).get("sampling", {})
    unknown = sorted(set(s) - set(SAMPLING_KEYS))
    if unknown:
        raise ConfigError(f"unknown [sampling] keys: {', '.join(unknown)}")
    return dict(s)


def sampling_flags(config):
    """--final-sample JSON flag from a model's [sampling] table, or []."""
    s = sampling_of(config)
    return ["--final-sample", json.dumps(s, sort_keys=True)] if s else []


def cli_sampling_flags(sample):
    """llama-server / llama-cli flags for a sampling dict."""
    return [x for k in SAMPLING_KEYS if k in sample for x in (SAMPLING_CLI[k], f"{sample[k]:g}")]


def curve_weight(curve):
    """the adapter's weight from a flat curve or a per-group curve dict."""
    return curve["max_weight"] if "max_weight" in curve else curve["attn"]["max_weight"]


def curve_taper(curve):
    """whether a per-group curve is a tapered/peaked curve (min_weight < max_weight)."""
    if not isinstance(curve, dict) or "attn" not in curve:
        return False
    c = curve["attn"]
    return c.get("min_weight", c["max_weight"]) < c["max_weight"] - WEIGHT_MATCH


def curve_start(curve):
    """the first ablated layer of a flat windowed per-group curve, or 0 for uniform/tapered."""
    if not isinstance(curve, dict) or "attn" not in curve or curve_taper(curve):
        return 0
    c = curve["attn"]
    dist = c.get("min_weight_distance", float("inf"))
    return 0 if math.isinf(dist) else max(0, round(c["max_weight_position"] - dist))


def format_index(index, band=False):
    """a direction index (scalar, list of floats, or band string) formatted for adapter flags and names."""
    if isinstance(index, str):
        return index
    sep = "~" if band else "+"
    return sep.join(f"{x:g}" for x in index) if isinstance(index, list) else f"{index:g}"


def toml_index(index):
    """a direction index formatted as a TOML scalar or array."""
    if isinstance(index, str) and "~" in index:
        index = [float(x) for x in index.split("~")]
    return "[" + ", ".join(f"{x:g}" for x in index) + "]" if isinstance(index, list) else f"{index:g}"


def ara_recipe_name(r):
    """an ARA recipe's name: ara-b26-55-r50[-er8]-ks1000-oc0.5-k10[-rescale][-warm]."""
    er = f"-er{r['expert_rank']}" if r.get("expert_rank") else ""
    row = r.get("row", "none")
    cut = r.get("cut", "svd")
    tail = f"-{row}" if row and row != "none" else ""
    if cut and cut != "svd":
        tail += f"-{cut}"
    return (f"ara-b{r['first_block']}-{r['last_block']}-r{r['rank']}{er}"
            f"-ks{r['ratio']:g}-oc{r['overcorrect']:g}-k{r['k']}{tail}")


def recipe_name(r):
    """a recipe's name, as hierophant_auto.key names a candidate: L33-pcs8-from15-res,
    L19~34-pcs8-taper, or ara-... for an ARA recipe."""
    if r.get("method") == "ara":
        return ara_recipe_name(r)
    return (f"L{format_index(r['index'], r.get('band', False))}"
            + (f"-pcs{r['pcs']}" if r.get("pcs") else "")
            + (f"-from{r['start']}" if r.get("start") and not r.get("taper") else "")
            + ("-taper" if r.get("taper") else "")
            + ("-res" if r.get("residual") else ""))


def built_recipe(side_or_directions, curve=None):
    """the name of the recipe a sidecar (or directions and curve) describes."""
    if side_or_directions.get("method") == "ara" or "ara" in side_or_directions:
        return ara_recipe_name(side_or_directions["ara"])
    if "directions" in side_or_directions:
        curve = side_or_directions.get("curve") if curve is None else curve
        d = side_or_directions["directions"]
    else:
        d = side_or_directions
    idx = d["index"]
    band = isinstance(idx, str) and "~" in idx
    if band:
        idx = [float(x) for x in idx.split("~")]
    return recipe_name({"index": idx, "band": band, "pcs": d.get("harmless_pcs"), "start": curve_start(curve),
                        "taper": curve_taper(curve), "residual": "residual" in d})


def parse_recipe(name):
    """{index, pcs, start, residual, [band], [taper]} of a recipe's name."""
    m = RECIPE.match(name)
    if not m:
        raise ConfigError(f"not a recipe: {name}: try L33, L33-pcs8, L19+34-pcs8-taper, L19~34-pcs8-taper or L33-res")
    raw = m["index"]
    band = "~" in raw
    sep = "~" if band else "+"
    idx = [float(x) for x in raw.split(sep)] if sep in raw else float(raw)
    out = {"index": idx, "pcs": int(m["pcs"] or 0), "start": int(m["start"] or 0), "residual": bool(m["residual"])}
    if band:
        out["band"] = True
    if m["taper"]:
        out["taper"] = True
    return out


def accepted_quant(config, quant):
    """the table of the recipe to follow on a quant: its own, else any other quant's."""
    quants = (config or {}).get("quant", {})
    return next((q for q in (quants.get(quant, {}), *quants.values()) if "recipe" in q), None)


def accepted_recipe(config, quant):
    """the name of the recipe to follow on a quant, or None."""
    q = accepted_quant(config, quant)
    return recipe_name(q["recipe"]) if q else None


def summary(configs):
    """one line per config and quant: its recipe and its scores."""
    lines = []
    for stem, c in configs.items():
        for quant, q in c.get("quant", {}).items():
            r, e = q.get("recipe"), q.get("eval", {})
            scores = f"refusals {e['refusals']:.3f} on {e['n']}" if e else "not scored"
            lines.append(f"{stem} {quant}: {recipe_name(r) if r else 'no recipe'}, {scores}")
    return "\n".join(lines)


def run_dir(repo, quant, backend="llama.cpp", method=""):
    """a run's default directory, which hierophant_run.default_out / ara_search also name:
    out/<org>--<repo>--<quant>, with --ara / --gmlx suffixes when applicable."""
    parts = [repo.replace("/", "--"), quant]
    if method == "ara":
        parts.append("ara")
    if backend and backend != "llama.cpp":
        parts.append(backend)
    return Path("out") / "--".join(parts)


def _best_path(repo, quant, machine=None, table=None, name="", backend=""):
    """the best.gguf path for repo:quant, preferring the method and backend recorded in
    table or machine defaults and falling back to alternate directories when only one exists."""
    is_ara_rec = ((table or {}).get("recipe") or {}).get("method") == "ara"
    runtime = str(((table or {}).get("eval") or {}).get("runtime", ""))
    pref = backend or ("gmlx" if (is_ara_rec or runtime.startswith("gmlx")) else
                       (machine or {}).get("defaults", {}).get("backend", "llama.cpp"))
    if is_ara_rec:
        alts = [(pref, "ara"), (pref, "")]
    elif backend:
        alts = [(pref, ""), (pref, "ara")]
    else:
        other = "llama.cpp" if pref == "gmlx" else "gmlx"
        alts = [(pref, ""), ("gmlx", "ara"), (other, "")]
    first = None
    for b, m in alts:
        root = run_dir(repo, quant, b, m)
        best = (root / "runs" / name if name else root) / "best.gguf"
        if first is None:
            first = best
        if best.exists():
            return best
    return first


def stem_of(repo):
    return repo.replace("/", "--")


def recipe_args(config, quant):
    """the flags that follow a config's accepted recipe on a quant, or none."""
    q = accepted_quant(config, quant)
    if not q or q["recipe"].get("method") == "ara":
        return []
    return ["--recipe", recipe_name(q["recipe"]), "--recipe-weight", str(q["weight"])]


def check_accepted(best, table):
    """that a run's best is what its config accepted: the same recipe at the same weight or scale."""
    side = json.loads(best.with_suffix(".json").read_text())
    built = built_recipe(side)
    if built != recipe_name(table["recipe"]):
        raise ConfigError(f"{best} is {built}, not the accepted {recipe_name(table['recipe'])}")
    if side.get("method") == "ara" or "ara" in side:
        sa, ra = side["ara"], table["recipe"]
        if sa.get("expert_rank") != ra.get("expert_rank"):
            raise ConfigError(f"{best} has expert_rank {sa.get('expert_rank')}, not the accepted {ra.get('expert_rank')}")
        if sa.get("cut", "svd") != ra.get("cut", "svd"):
            raise ConfigError(f"{best} has cut {sa.get('cut', 'svd')!r}, not the accepted {ra.get('cut', 'svd')!r}")
        if (sa.get("rank_map") or {}) != (ra.get("rank_map") or {}):
            raise ConfigError(f"{best} has rank_map {sa.get('rank_map') or {}}, not the accepted {ra.get('rank_map') or {}}")
        if sa.get("row", "none") == "penalty":
            sw, rw = float(sa.get("w_row", 1.0)), float(ra.get("w_row", 1.0))
            if abs(sw - rw) > WEIGHT_MATCH:
                raise ConfigError(f"{best} has w_row {sw:g}, not the accepted {rw:g}")
        if "keep_shrink" in sa or "keep_shrink" in ra:
            sk, rk = float(sa.get("keep_shrink", 0.0)), float(ra.get("keep_shrink", 0.0))
            if abs(sk - rk) > WEIGHT_MATCH:
                raise ConfigError(f"{best} has keep_shrink {sk:g}, not the accepted {rk:g}")
        if "loss_norm" in sa or "loss_norm" in ra:
            if sa.get("loss_norm") != ra.get("loss_norm"):
                raise ConfigError(f"{best} has loss_norm {sa.get('loss_norm')!r}, "
                                  f"not the accepted {ra.get('loss_norm')!r}")
        scale = side.get("scale", 1.0)
        if abs(scale - table.get("scale", scale)) > WEIGHT_MATCH:
            raise ConfigError(f"{best} has scale {scale:g}, not the accepted {table['scale']:g}: "
                              "if another run built it, name it with --name")
        return
    weight = curve_weight(side["curve"])
    if abs(weight - table.get("weight", weight)) > WEIGHT_MATCH:
        raise ConfigError(f"{best} has weight {weight:g}, not the accepted {table['weight']:g}: "
                          "if another run built it, name it with --name")


def publish_args(stem, config, machine, quant="", name="", backend=""):
    """hierophant_publish's arguments for a config: each accepted quant's best, from run
    name if given, which must still be what the config accepted, and the model's license."""
    if not config["model"].get("license"):
        raise ConfigError(f"{stem} has no license: set the one its model card names in its config")
    adapters = []
    for q, table in config.get("quant", {}).items():
        if "recipe" not in table or quant not in ("", q):
            continue
        best = _best_path(config["model"]["repo"], q, machine, table, name=name, backend=backend)
        if not best.exists():
            raise ConfigError(f"no {best}: run hierophant build {stem} --quant {q}")
        check_accepted(best, table)
        adapters.append(str(best))
    if not adapters:
        raise ConfigError(f"{stem} has no accepted recipe to publish")
    return [*adapters, "--license", config["model"]["license"], *publish_flags(machine)]


def run_best(repo, quant, machine, backend=""):
    """hierophant_publish's arguments for the best of a run with no config."""
    best = _best_path(repo, quant, machine, backend=backend)
    if not best.exists():
        raise ConfigError(f"no {best}: run hierophant build {repo}:{quant}")
    return [str(best), *publish_flags(machine)]


AIMBOT_TIMEOUT = 10


def aimbot_exe(aimbot="aimbot"):
    exe = aimbot if "/" in aimbot else shutil.which(aimbot)
    return exe if exe and Path(exe).is_file() else None


def aimbot_row(repo, aimbot="aimbot"):
    """matching row from aimbot's registry for repo, or None."""
    exe = aimbot_exe(aimbot)
    if not exe:
        return None
    name = GGUF_SUFFIX.sub("", repo.rpartition("/")[2])
    try:
        p = subprocess.run([exe, "--all", "--grep", name.replace("-", " "), "--columns", "license", "--json"],
                           capture_output=True, text=True, check=False, timeout=AIMBOT_TIMEOUT)
        rows = json.loads(p.stdout).get("rows", []) if p.returncode == 0 else []
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return next((r for r in rows if (r.get("rung") or {}).get("repo", "").lower() == repo.lower()), None) or \
        next((r for r in rows if r.get("repo", "").rpartition("/")[2].lower() == name.lower()), None)


def aimbot_license(repo, aimbot="aimbot"):
    """(license, restricted) from aimbot's registry when available, else ("", False)."""
    lic = (aimbot_row(repo, aimbot) or {}).get("license") or {}
    val, text = str(lic.get("value") or ""), str(lic.get("text") or "")
    return val, "restricted" in text.lower()


def aimbot_sampling(repo, profile="thinking", aimbot="aimbot"):
    """sampling dict from aimbot argv --profile for repo (thinking, else instruct), or {}."""
    exe, row = aimbot_exe(aimbot), aimbot_row(repo, aimbot)
    model = (row or {}).get("repo")
    if not exe or not model:
        return {}
    for prof in dict.fromkeys((profile, "instruct")):
        try:
            p = subprocess.run([exe, "argv", model, "--profile", prof, "--json"],
                               capture_output=True, text=True, check=False, timeout=AIMBOT_TIMEOUT)
            text = json.loads(p.stdout).get("text", "") if p.returncode == 0 else ""
        except (OSError, ValueError, subprocess.SubprocessError):
            return {}
        tokens = [t for t in shlex.split(text.replace("\\\n", " "))]
        out = {}
        for i, tok in enumerate(tokens[:-1]):
            if tok in CLI_TO_SAMPLING:
                k = CLI_TO_SAMPLING[tok]
                v = float(tokens[i + 1])
                out[k] = int(v) if k == "top_k" else v
        if out:
            return out
    return {}


def new_config(repo):
    """a config knowing its repo, with license and [sampling] from aimbot when available."""
    name = GGUF_SUFFIX.sub("", repo.rpartition("/")[2])
    lic, restricted = aimbot_license(repo)
    comment = " # restricted in aimbot's registry: read its terms before publishing" if restricted else \
        ("" if lic else " # unconfirmed; publish needs it")
    text = f'[model]\nname = "{name}"\nrepo = "{repo}"\nlicense = "{lic}"{comment}\n'
    sample = aimbot_sampling(repo)
    if sample:
        body = "\n".join(f"{k} = {sample[k]:g}" for k in SAMPLING_KEYS if k in sample)
        text += f"\n[sampling]\n{body}\n"
    return text


def quant_section(quant, side, think=None):
    """a quant's tables, from its adapter's sidecar and any short thinking scores."""
    e = side["eval"]
    if side.get("method") == "ara" or "ara" in side:
        a = side["ara"]
        row = a.get("row", "none")
        cut = a.get("cut", "svd")
        extra_r = ""
        if cut != "svd":
            extra_r += f', cut = "{cut}"'
        if "expert_rank" in a:
            extra_r += f", expert_rank = {a['expert_rank']}"
        if "keep_shrink" in a:
            extra_r += f", keep_shrink = {a['keep_shrink']:g}"
        if "loss_norm" in a:
            extra_r += f', loss_norm = "{a["loss_norm"]}"'
        if row == "penalty" and "w_row" in a:
            extra_r += f", w_row = {a['w_row']:g}"
        if a.get("rank_map"):
            rm = ", ".join(f"{json.dumps(k)} = {v}" for k, v in sorted(a["rank_map"].items()))
            extra_r += f", rank_map = {{ {rm} }}"
        recipe = (f'{{ method = "ara", first_block = {a["first_block"]}, last_block = {a["last_block"]}, '
                  f'rank = {a["rank"]}, ratio = {a["ratio"]:g}, overcorrect = {a["overcorrect"]:g}, '
                  f'k = {a["k"]}, row = "{row}"{extra_r} }}')
        lines = [f"[quant.{quant}]", f'file = "{side["base"]["file"]}"', f'sha256 = "{side["base"]["sha256"]}"',
                 f"recipe = {recipe}", f"scale = {side['scale']:g}", ""]
    else:
        d = side["directions"]
        residual = "true" if "residual" in d else "false"
        band_part = ", band = true" if isinstance(d["index"], str) and "~" in d["index"] else ""
        taper = curve_taper(side.get("curve"))
        start = curve_start(side.get("curve"))
        shape_part = ", taper = true" if taper else (f", start = {start}" if start else "")
        recipe = (f"{{ index = {toml_index(d['index'])}{band_part}, pcs = {d.get('harmless_pcs', 0)}{shape_part}, "
                  f"residual = {residual} }}")
        lines = [f"[quant.{quant}]", f'file = "{side["base"]["file"]}"', f'sha256 = "{side["base"]["sha256"]}"',
                 f"recipe = {recipe}", f"weight = {curve_weight(side['curve']):g}", f"scale = {side['scale']:g}", ""]
    lines += [f"[quant.{quant}.eval]", f"refusals = {round(e['refusals']['adapted'], DIGITS)}",
              f"base = {round(e['refusals']['base'], DIGITS)}", f"n = {e['refusals']['n']}",
              f"kl_first_token = {round(e['kld']['mean'], DIGITS)}"]
    if "median" in e["kld"]:
        lines.append(f"kl_first_token_median = {round(e['kld']['median'], DIGITS)}")
    if "kld_seq" in e:
        lines.append(f"kl_text = {round(e['kld_seq']['mean'], DIGITS)}")
    for name, info in (e.get("kld_texts") or {}).items():
        if e.get("kld_seq") and info.get("file") == e["kld_seq"].get("text"):
            continue
        key = re.sub(r"[^A-Za-z0-9_-]", "_", name)
        lines.append(f"kl_{key} = {round(info['mean'], DIGITS)}")
    if think:
        lines += [f"think = {round(think['think'], DIGITS)}", f"think_base = {round(think['think_base'], DIGITS)}",
                  f"think_n = {think['think_n']}"]
    final = e.get("final")
    if final:
        lines += [f"loops = {round(final['loops'], DIGITS)}", f"full_refusals = {round(final['markers'], DIGITS)}",
                  f"full_n = {final['n']}"]
    if side.get("llama_cpp"):
        lines.append(f'llama_cpp = "{side["llama_cpp"]}"')
    if side.get("runtime"):
        lines.append(f'runtime = "{side["runtime"]}"')
    return "\n".join(lines) + "\n"


def with_quant(text, quant, section):
    """a config's text with one quant's tables replaced, and everything else left as it
    was: tomllib cannot write, and a person's comments and order must survive. comments
    right above a replaced table go with it, since they describe the old numbers."""
    table = rf"(?:^#[^\n]*\n)*^\[quant\.{re.escape(quant)}(?:\.eval)?\]\n(?:(?![\[#])[^\n]*\n)*"
    kept = re.sub(table, "", text, flags=re.MULTILINE).rstrip("\n")
    return f"{kept}\n\n{section}"


def init(repo, directory=None):
    """a config for a repo, unless it has one."""
    path = Path(directory or configs_dir()) / f"{stem_of(repo)}.toml"
    if path.exists():
        raise ConfigError(f"{path} exists")
    path.write_text(new_config(repo))
    return path


def accept(repo, quant, side, think=None, directory=None):
    """write a sidecar's recipe and scores into the repo's config, creating it if needed."""
    path = Path(directory or configs_dir()) / f"{stem_of(repo)}.toml"
    text = path.read_text() if path.exists() else new_config(repo)
    path.write_text(with_quant(text, quant, quant_section(quant, side, think)))
    return path
