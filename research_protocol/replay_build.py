"""Materialize a fresh, owner-only replay checkout. No network or API calls."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

from pipeline.io import filehash, read, save
from . import materialize as base, replay_input, replay_retry, replay_serial
from generation.records import digest

ROOT = Path(__file__).resolve().parents[1]
MODULE = Path(__file__).resolve().parent


def cache_identical_humans(checkout):
    gen = checkout / "generation"
    shutil.copyfile(MODULE / "source_cache.py", gen / "study_sources.py")
    shutil.copyfile(MODULE / "replay_reuse.py", gen / "study_reuse.py")
    base.edit(gen / "study_sources.py", '"iter002-continuation60-v1"', '"replay16-v42-80-v1"')
    base.edit(gen / "study_sources.py", '"iter034b-commission60-v1"', '"replay16-v02-80-v1"')
    base.edit(gen / "study_sources.py",
              '    # Some first-pass records may already have been copied from the original strict arm.\n'
              '    # There is no shared checkpoint between that arm and the independent V2 control.\n', '')
    it = checkout / "pipeline/iteration.py"
    base.edit(it, "from generation.runner import generate",
              "from generation.runner import generate\n"
              "from generation.study_reuse import previous_for_sources, verify_human")
    base.edit(it, "synthetic=args.synthetic, previous=parent)",
              "synthetic=args.synthetic, previous=previous_for_sources(result, parent, args.synthetic))\n"
              "                            verify_human(result, records)")


def configure(checkout, pair):
    key, direct = pair["key"], pair["kind"] == "direct"
    gen = checkout / "generation"
    if (gen / "runner.py").samefile(ROOT / "generation/runner.py"):
        raise ValueError("Isolated checkout required")
    base.wide(checkout, "wide-rewrite" if direct else "wide-low", inherit=False)
    if not direct:
        base.isolate_screening(checkout)
    base.discovery_order(checkout)
    base.edit(gen / "runner.py", '"fresh600-v1"', '"'+replay_input.PANEL+'"')
    base.fast_dictionary(checkout)
    replay_retry.install(checkout)
    save(checkout / "prompts/pair.json", pair)
    if key == "v57":
        replay_serial.install(checkout)
    else:
        for mod in ("replay_early", "replay_middle", "replay_fields"):
            shutil.copyfile(MODULE / (mod + ".py"), gen / (mod + ".py"))
        if "context_sha256" in pair:
            shutil.copyfile(MODULE / "replay_context.py", gen / "replay_context.py")
        code = (MODULE / "replay_render.py").read_text(encoding="utf-8")
        if direct:
            original = (MODULE / "render.py").read_text(encoding="utf-8")
            code += "\n\n" + original[original.index("def verify_direct("):]
        (gen / "study_render.py").write_text(code, encoding="utf-8")
        with (gen / "replay_quality.py").open("a", encoding="utf-8") as f:
            f.write('''

_basic = reason


def reason(stage, response, source, screen):
    from .study_render import additional_reason
    return _basic(stage, response, source, screen) or additional_reason(stage, response, source)
''')
    defaults, protocol = gen / "defaults.json", gen / "protocol.py"
    first = pair["writer"] if direct else pair["first"]
    settings = dict(read(defaults), reasoning_effort=first, timeout_seconds=60, retry_max_seconds=60)
    if not direct:
        settings["article_reasoning_effort"] = pair["writer"]
    if first == "max":
        base.edit(protocol, '!= "low":', '!= "max":')
        base.edit(protocol, "requires low reasoning", "requires max reasoning")
    sampling = {k: pair[k] for k in ("temperature", "top_p") if k in pair}
    if sampling:
        settings["article_sampling"] = sampling
        line = '        body["max_completion_tokens"] = config["article_max_completion_tokens"]'
        base.edit(protocol, line, '        body.update(config["article_sampling"])\n' + line)
    save(defaults, settings)
    # A worker may measure while another generates. Serialize all replay GPU work.
    it = checkout / "pipeline/iteration.py"
    base.edit(it, '                        state.progress("corpus", 0, len(sources))\n'
              '                        with span("pipeline.corpus"):\n'
              '                            samples = corpus(result, sources, generated)',
              '''                        if len(generated) != 80 or any(r["status"] != "ok" for r in generated):
                            raise ValueError("Incomplete replay, stop before measurement")
                        state.progress("corpus", 0, len(sources))
                        with span("pipeline.corpus"):
                            samples = corpus(result, sources, generated)''')
    base.edit(it, '                        with span("pipeline.measure"):',
              '''                        import fcntl
                        with (Path.home() / ".scidat-replay16-gpu.lock").open("a") as gpu, span("pipeline.measure"):
                            fcntl.flock(gpu.fileno(), fcntl.LOCK_EX)''')
    if key not in {"v42", "v02", "v44"}:
        cache_identical_humans(checkout)
    for folder in (gen, checkout / "pipeline", checkout / "transforms"):
        for path in folder.glob("*.py"):
            compile(path.read_text(encoding="utf-8"), str(path), "exec")


def git(path, *args, env=None):
    return subprocess.check_output(["git", *args], cwd=path, text=True, env=env).strip()


def prepare(root, key):
    # The historical inventory uses its own validator in the clean source checkout.
    from .replay_catalog import pair_for, version
    replay_input.verify(root)
    pair, name = pair_for(key), version(key)
    dst = root / "code" / name
    receipt = root / "checks" / (name + "-code.json")
    if (dst.exists() or receipt.exists() or dst.resolve().is_relative_to(ROOT)
            or git(ROOT, "status", "--porcelain", "--untracked-files=no")):
        raise ValueError("New checkout and clean source required")
    ref = git(ROOT, "rev-parse", "HEAD")
    git(ROOT, "clone", "-q", "--local", str(ROOT), str(dst))
    if git(dst, "rev-parse", "HEAD") != ref:
        raise ValueError("Checkout drift")
    if key in {"v49", "v50", "v56", "v58", "v59"}:
        from .replay_context import prepare as context
        pair["context_sha256"] = context(root, key, dst)
    configure(dst, pair)
    git(dst, "add", "--", "generation", "pipeline/iteration.py", "pipeline/segment_source.py",
        "transforms/dictionaries.py", "prompts/pair.json")
    owner = git(ROOT, "show", "-s", "--format=%an%x00%ae", ref).split("\0")
    env = os.environ.copy()
    for role in ("AUTHOR", "COMMITTER"):
        env["GIT_" + role + "_NAME"], env["GIT_" + role + "_EMAIL"] = owner
    git(dst, "commit", "-qm", "Materialize " + name + " from " + ref, env=env)
    for path in (".runtime", ".env"):
        (dst / path).symlink_to((root / "release-validation" / path).resolve(strict=True))
    subprocess.run([sys.executable, "-B", "-m", "research_protocol.replay_build",
                    str(root), key, "--verify", digest(pair)], cwd=dst, check=True)
    save(receipt, dict(arm=key, source=ref, run_id=name, indexed=True,
                       git_head=git(dst, "rev-parse", "HEAD"), pair=filehash(dst / "prompts/pair.json"),
                       profile=filehash(dst / "profiles/final.json")))
    return dst


def verify(root, key, fingerprint):
    from generation.protocol import request, settings, validate_pair
    from generation.limits import effective
    from pipeline.iteration import sources_from
    pair = read(ROOT / "prompts/pair.json")
    validate_pair(pair)
    if pair["key"] != key or digest(pair) != fingerprint:
        raise ValueError("Unregistered prompt change")
    cfg = settings({})
    if (cfg["concurrency"] != 20 or effective(cfg)["idle_seconds"] != 60
            or effective(cfg)["retry_seconds"] != 60 or cfg["article_max_completion_tokens"] != 65536):
        raise ValueError("Execution limit mismatch")
    _, sources = sources_from(root / "datasets" / replay_input.PANEL)
    first = "article" if pair["kind"] == "direct" else "summary"
    for source in sources:
        body = request(cfg, pair[first], first, source)
        if not body["messages"] or body["reasoning_effort"] != pair["first"]:
            raise ValueError("Initial request mismatch")
    print("verified", key, len(sources), "initial requests without transport", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("key")
    parser.add_argument("--verify", metavar="PAIR_SHA256")
    args = parser.parse_args()
    os.umask(0o077)
    root = args.root.resolve(strict=True)
    if args.verify:
        verify(root, args.key, args.verify)
    else:
        prepare(root, args.key)
