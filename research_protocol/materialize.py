"""Make one isolated study checkout from tracked source, leaving the release unchanged."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

from pipeline.io import filehash, read, save

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / 'research_protocol'
ARMS = {
    'commission': 'iter034-commission60-v1',
    'rewrite': 'iter035-rewrite60-v1',
    'frozen': 'iter002-continuation60-v1',
}


def edit(path, old, new):
    data = path.read_text(encoding="utf-8")
    if data.count(old) != 1:
        raise ValueError(f"Unexpected base version in {path.name}")
    path.write_text(data.replace(old, new), encoding="utf-8")


def live(checkout, mode):
    gen = checkout / "generation"
    shutil.copyfile(MODULE / (mode + ".json"), checkout / "prompts/pair.json")
    shutil.copyfile(MODULE / 'render.py', gen / 'study_render.py')
    defaults = gen / 'defaults.json'
    save(defaults, dict(read(defaults), reasoning_effort='low'))
    protocol = gen / 'protocol.py'
    text = protocol.read_text(encoding='utf-8')
    begin = text.index('def parameters(')
    end = text.index('    body = {"model":')
    text = text[:begin] + '''from .study_render import messages_for, validate_pair


def request(config, template, stage, source, summary=None):
    messages = messages_for(template, stage, source, summary)
''' + text[end:]
    protocol.write_text(text.replace('!= "max":', '!= "low":').replace('requires max reasoning',
                                                                       'requires low reasoning'), encoding='utf-8')
    if mode == 'commission':
        edit(gen / 'screening.py', '    normalized = " ".join(summary.split())',
             r'''    normalized = " ".join(summary.split())
    # Only for recognizing labels. The actual normalized reply still goes to the writer intact.
    normalized = re.sub(r"\*\*(Содержание|Профиль|Content|Profile)(\s*:?)\*\*", r"\1\2",
                        normalized, flags=re.IGNORECASE)''')
    elif mode == 'rewrite':
        edit(gen / 'runner.py', 'self.stage(sid, "summary")', 'self.stage(sid, "article")')
        edit(gen / 'runner.py', 'summary = self.rows[sid].get("summary") if stage == "article" else None',
             'summary = None  # The entire source is the one and only model input.')
        edit(checkout / 'pipeline/segment_source.py', '        for key in ("summary_meta", "article_meta"):',
             '''        from generation.study_render import verify_direct
        verify_direct(parent, source, article)
        for key in ("article_meta",):''')


def offline(checkout):
    shutil.copyfile(MODULE / 'frozen.py', checkout / 'generation/study_frozen.py')
    code = checkout / 'pipeline/iteration.py'
    edit(code, 'from generation.runner import generate', 'from generation.study_frozen import generate')
    edit(code, '        if not args.synthetic and not variant:', '        if not args.synthetic and not variant:\n'
         '            if not os.environ.get("SCIDAT_FROZEN_RESULT"):\n'
         '                raise ValueError("Frozen experiment needs a verified parent")')
    # No transport in this adapter. Allow the offline control to run beside the live generator.
    edit(code, '            # All checkouts under the same server account share the production quota.\n'
         '            locks.enter_context(production_lock())',
         '            # Frozen parent records only. This checkout cannot send model requests.')
    edit(code, 'generation=not variant,', 'generation=False,')


def fast_dictionary(checkout):
    file = checkout / "transforms/dictionaries.py"
    source = (MODULE / 'indexed_ru.py').read_text(encoding="utf-8")
    edit(file, 'def lookup(lang, path):', source + '\n\ndef lookup(lang, path):')
    edit(file, '        from ruwordnet import RuWordNet\n        reader = RuWordNet(str(path))',
         '        reader = IndexedRuWordNet(path)')


def materialize(root, mode, indexed):
    dst = root / 'code' / ARMS[mode]
    if dst.exists() or dst.resolve().is_relative_to(ROOT):
        raise ValueError('Use a new private checkout outside the release tree')
    dst.parent.mkdir(exist_ok=True, parents=True)
    ref = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=ROOT):
        raise ValueError("Tracked source has changes")
    subprocess.run(["git", "clone", "-q", "--no-local", "--single-branch", str(ROOT), str(dst)], check=True)
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dst, text=True).strip() != ref:
        raise ValueError("Checkout drift")
    if mode == "frozen":
        offline(dst)
    else:
        live(dst, mode)
    if indexed:
        fast_dictionary(dst)
    # Only tracked code and a single source module are allowed in the local implementation commit.
    subprocess.run(["git", "add", "-u", "--", "generation", "transforms", "prompts", "pipeline"],
                   cwd=dst, check=True)
    name = "study_frozen.py" if mode == "frozen" else "study_render.py"
    subprocess.run(["git", "add", "--", "generation/" + name], cwd=dst, check=True)
    subprocess.run(["git", "-c", "user.name=SciDat laboratory", "-c", "user.email=scidat@localhost",
                    "commit", "-qm", "Materialize " + ARMS[mode] + " from " + ref], cwd=dst, check=True)
    # This checkout is private, even its remote points only to a local repository.
    (dst / ".runtime").symlink_to((root / "release-validation/.runtime").resolve(strict=True))
    if mode != "frozen":
        (dst / ".env").symlink_to((root / "release-validation/.env").resolve(strict=True))
    info = dict(arm=mode, source=ref, run_id=ARMS[mode], indexed=indexed,
                git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dst, text=True).strip(),
                pair=filehash(dst / "prompts/pair.json"), profile=filehash(dst / "profiles/final.json"))
    save(root / "checks" / (ARMS[mode] + "-code.json"), info)
    print(info, flush=True)
    subprocess.run([sys.executable, "-B", "-m", "research_protocol.preflight", str(root), mode],
                   cwd=dst, check=True)


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('root', type=Path)
    args.add_argument('mode', choices=ARMS)
    args.add_argument('--indexed', action='store_true')
    parsed = args.parse_args()
    os.umask(0o077)
    materialize(parsed.root.resolve(strict=True), parsed.mode, parsed.indexed)
