"""Make one isolated study checkout from tracked source, leaving the release unchanged."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

from pipeline.io import filehash, read, save
from .assignment import FIXED, PARENT as ASSIGNMENT_PARENT, proposal
from .extract_plan import EXTRACT, TASK, proposal as extract_proposal
from .stage_design import DESIGN, proposal as stage_proposal
from . import edition, serial, workshop
from .replication import FRESH, CONTROL, PILOT

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / 'research_protocol'
NIGHT = {'night-a': {}, 'night-t70': {'temperature': 0.70}, 'night-p85': {'top_p': 0.85},
         'night-t115': {'temperature': 1.15}, 'night-b': {}, 'night-p85-large': {'top_p': 0.85},
         'night-repeat-large': {}}
SPECIALIST = {"specialist-request": PILOT, "specialist-evidence": "iter039-evidence60-v1"}
PROSPECTIVE = {
    # Mode -> run, panel, first-stage template (None means V38).
    "discovery-base": ("iter042-plain120-v1", "fresh120-discovery-v1", None),
    "discovery-materials": ("iter043-materials120-v1", "fresh120-discovery-v1", "materials.json"),
    "discovery-task": ("iter044-task120-v1", "fresh120-discovery-v1", "task_only.json"),
}
REFRESHED = {
    "refresh-base": ("iter051-plain240-v2", "refresh240-development-v1", None),
    "refresh-colleague": ("iter052-colleague240-v1", "refresh240-development-v1", "colleague.json"),
}
ARMS = {
    **workshop.ARMS,
    edition.MODE: edition.NAME,
    serial.MODE: serial.NAME,
    **{mode: spec[0] for mode, spec in DESIGN.items()},
    **{mode: spec[0] for mode, spec in REFRESHED.items()},
    **EXTRACT,
    **{mode: spec[0] for mode, spec in FIXED.items()},
    **{mode: spec[0] for mode, spec in PROSPECTIVE.items()},
    'specialist-request': 'iter040-specialist-request60-v2',
    'specialist-evidence': 'iter041-specialist-evidence60-v1',
    **{k: 'night14-' + k[6:] + ('-260-v1' if k.endswith('large') else '-60-v1') for k in NIGHT},
    'evidence': 'iter039-evidence60-v1',
    'replication': FRESH,
    'replication-control': CONTROL,
    'commission': 'iter034-commission60-v1',
    'continuation': 'iter034b-commission60-v1',
    'author-max': 'iter036-commission-max60-v1',
    'wide-max': 'iter036a-commission-max65k60-v1',
    'wide-low': 'iter036b-commission-low65k60-v1',
    'wide-rewrite': 'iter035a-rewrite65k60-v1',
    'plain-max': 'iter037a-plain-max60-v1',
    'plain-low': 'iter037b-plain-low60-v1',
    'plain-rewrite': 'iter035b-plain-rewrite60-v1',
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


def continue_commission(checkout, inherit=True):
    """Keep all prior real replies and admit compact inputs with non-standard labels."""
    live(checkout, 'commission')
    gen = checkout / "generation"
    pair = checkout / "prompts/pair.json"
    save(pair, dict(read(pair), id='scidat-commission-v34b',
                    delta='Same wire messages. When label parsing fails, the whole request '
                          'is a conservative upper bound for the content limit.'))
    edit(gen / 'screening.py', '    return result\n', '''    if result["reason"] == SUMMARY_BLOCKS_INVALID:
        # A compact, nonempty request cannot exceed the content ceiling, whatever its labels.
        upper = len(" ".join(summary.split()))
        if upper and 2 * upper <= source_chars:
            result.update(reason=None, admission="entire_request_within_cap",
                          content_upper_bound=upper, original_failure=SUMMARY_BLOCKS_INVALID)
    return result
''')
    if not inherit:
        return
    shutil.copyfile(MODULE / 'inherit.py', gen / 'study_inherit.py')
    edit(gen / 'runner.py', '            job.prepare()', '''            job.prepare()
            if not self.synthetic:
                from .study_inherit import reuse
                reuse(job, self.out)''')
    iteration = checkout / 'pipeline/iteration.py'
    edit(iteration, 'from generation.runner import generate',
         'from generation.runner import generate\nfrom generation.study_inherit import resolve_previous')
    edit(iteration, 'synthetic=args.synthetic, previous=parent)',
         'synthetic=args.synthetic, previous=resolve_previous(result, parent, args.synthetic))')


def author_max(checkout, inherit=True):
    """Experimental contrast: send the same intermediate material at higher effort."""
    continue_commission(checkout, inherit)
    gen = checkout / "generation"
    pair, defaults = checkout / "prompts/pair.json", gen / 'defaults.json'
    save(pair, dict(read(pair), id="scidat-commission-v36",
                    hypothesis="Test the effect of max reasoning on the writer at fixed input and cap.",
                    delta="Reuse only original intermediate requests and responses. Change writer effort."))
    save(defaults, dict(read(defaults), article_reasoning_effort='max'))
    edit(gen / 'protocol.py', '        body["max_completion_tokens"] = config["article_max_completion_tokens"]',
         '''        if config["article_reasoning_effort"] != "max":
            raise ValueError("This arm uses max for the author")
        body["reasoning_effort"] = config["article_reasoning_effort"]
        body["max_completion_tokens"] = config["article_max_completion_tokens"]''')


def wide(checkout, mode, inherit=True):
    """Matched request budgets, including a direct control. One generator per account."""
    gen = checkout / "generation"
    if mode == 'wide-rewrite':
        live(checkout, 'rewrite')
    else:
        author_max(checkout, inherit)
        edit(gen / 'protocol.py', '''        if config["article_reasoning_effort"] != "max":''',
             '''        if config["article_reasoning_effort"] not in ("low", "max"):''')
        edit(gen / 'protocol.py', 'This arm uses max for the author', 'Unknown author effort')
    pair, defaults = checkout / "prompts/pair.json", gen / 'defaults.json'
    config = dict(read(defaults), article_max_completion_tokens=65536, stream_deadline_seconds=7200)
    if mode != 'wide-rewrite':
        config['article_reasoning_effort'] = mode.split('-')[1]
    save(defaults, config)
    experiment = read(pair)
    save(pair, dict(experiment, id='scidat-' + ARMS[mode],
                    delta=experiment['delta'] + ' Use the common 65536 completion budget and 7200s deadline.'))
    code = checkout / 'pipeline/iteration.py'
    edit(code, '''        if not args.synthetic and not variant:
            # All checkouts under the same server account share the production quota.
            locks.enter_context(production_lock())
''', '')
    # No call or retry can escape this scope. Model-free measurement can overlap the next generator.
    edit(code, '                        with span("pipeline.generation"):',
         '''                        guard = nullcontext() if args.synthetic else production_lock()
                        with guard, span("pipeline.generation"):''')


def plain(checkout, mode, inherit=True):
    """Keep the original request intact and state a plain-text delivery requirement."""
    wide(checkout, mode.replace('plain-', 'wide-'), inherit)
    path = checkout / "prompts/pair.json"
    pair, suffix = read(path), read(MODULE / 'delivery.json')
    for language in ('ru', 'en'):
        form = pair["article"][language]
        if mode == 'plain-rewrite':
            form["text"] = form["text"].replace("\n\n---\n{text}", "\n\n" + suffix[language] + "\n\n---\n{text}")
        else:
            form["text"] += "\n\n" + suffix[language]
    pair.update(id='scidat-' + ARMS[mode], delivery=suffix,
                delta=pair['delta'] + ' Add a plain-text output contract in both languages.')
    save(path, pair)
    if not inherit:
        save(path,dict(pair,id='scidat-'+FRESH,
                  hypothesis='Independent replication of the two-stage plain assignment on new sources.',
                  delta='Both stages use fresh requests. Identical low settings and messages to the pilot.'))
        return
    gen = checkout / 'generation'
    if mode != 'plain-rewrite':
        edit(gen / 'study_inherit.py',
             "              and current['pair']['article'] == snap['pair']['article']",
             """              and current['pair']['article'] == {
                  lang:dict(form, text=form['text'] + '\\n\\n' + current['pair']['delivery'][lang])
                  for lang, form in snap['pair']['article'].items()}""")
    shutil.copyfile(MODULE / 'source_cache.py', gen / 'study_sources.py')
    code = checkout / 'pipeline/iteration.py'
    edit(code, 'from generation.runner import generate',
         'from generation.runner import generate\nfrom generation.study_sources import verified_previous')
    old = 'parent' if mode == 'plain-rewrite' else 'resolve_previous(result, parent, args.synthetic)'
    edit(code, 'synthetic=args.synthetic, previous=' + old + ')',
         'synthetic=args.synthetic, previous=verified_previous(result, parent, args.synthetic))')


def evidence(checkout):
    """Only the first-stage messages differ from V37b. Do not inherit any live response."""
    plain(checkout, 'plain-low', inherit=False)
    path = checkout / "prompts/pair.json"
    pair = read(path)
    pair.update(id="scidat-"+ARMS["evidence"], summary=read(MODULE/"evidence.json"),
                hypothesis="A self-contained brief preserves purpose and limits unsupported claims.",
                delta="Supply actual evidence before defining a feasible task. Keep the V37b writer unchanged.")
    save(path,pair)
    shutil.copyfile(MODULE / 'source_cache.py', checkout / 'generation/study_sources.py')
    code = checkout/'pipeline/iteration.py'
    edit(code,'from generation.runner import generate',
         'from generation.runner import generate\nfrom generation.study_sources import verified_previous')
    edit(code,'synthetic=args.synthetic, previous=parent)',
         'synthetic=args.synthetic, previous=verified_previous(result, parent, args.synthetic))')


def specialist(checkout, mode):
    """One writer-system change on each of two already completed sets of briefs."""
    plain(checkout, 'plain-low')
    gen = checkout / "generation"
    path = checkout / "prompts/pair.json"
    pair = read(path)
    if mode == "specialist-evidence":
        pair["summary"] = read(MODULE / "evidence.json")
    systems = read(MODULE / "specialist.json")
    for lang in ("ru", "en"):
        pair["article"][lang]["system"] = systems[lang]
    pair.update(id="scidat-" + ARMS[mode], parent_writer=SPECIALIST[mode],
                hypothesis="A situated specialist can develop evidence without switching to generic advice.",
                delta="Keep the actual brief and writer user message. Change the writer system message only.",
                rationale="Compare within each frozen brief family before comparing across families.")
    save(path, pair)
    # Each parent of a first-stage response must be the original producing checkout.
    # The V37b pilot inherited its first stage from V34 with a smaller writer cap.
    inherited = gen / 'study_inherit.py'
    shutil.copyfile(MODULE/'inherit.py', inherited)
    edit(inherited, "              and current['pair']['article'] == snap['pair']['article']",
         "              and valid_writer(current['pair'], snap['pair'])")
    edit(inherited, 'def inherit_index(out):',
         'def inherit_index(out):\n    from research_protocol.writer_trial import valid_writer')
    if mode == "specialist-evidence":
        edit(inherited, 'STRICT = "iter034-commission60-v1"', 'STRICT = "'+SPECIALIST[mode]+'"')
        old = inherited.read_text(encoding="utf-8")
        # Unlike V34, V39 uses exactly the current budgets and writer effort.
        edit(inherited, old[old.index("        base_generation ="):old.index("        check(dict(cfg,")],
             '        base_generation = cfg["generation"]\n')


def night(checkout, mode):
    """Same first-stage replies, same writer, one optional extra field in the writer request."""
    plain(checkout, 'plain-low')
    gen = checkout / "generation"
    pair, defaults = checkout / 'prompts/pair.json', gen / 'defaults.json'
    save(defaults, dict(read(defaults), article_sampling=NIGHT[mode]))
    save(pair, dict(read(pair), id='scidat-'+ARMS[mode],
                    hypothesis='Does the requested sampler change the gaps beyond repeat variation?',
                    delta='Frozen brief and plain writer. Extra writer request fields: '+repr(NIGHT[mode])))
    part = '        body["max_completion_tokens"] = config["article_max_completion_tokens"]'
    edit(gen / 'protocol.py', part,
         '        if config["article_sampling"] != '+repr(NIGHT[mode])+':\n'
         '            raise ValueError("Wrong writer sampling request")\n'
         '        body.update(config["article_sampling"])\n'+part)
    inherited = gen/'study_inherit.py'
    if mode.endswith('large'):
        shutil.copyfile(MODULE/'inherit.py', inherited)
        edit(inherited, 'STRICT = "iter034-commission60-v1"', 'STRICT = "'+FRESH+'"')
        edit(inherited, "if k != 'article_reasoning_effort'", "if k != 'article_sampling'")
        edit(inherited, "if author and base_generation['article_max_completion_tokens'] == 65536:",
             "if author and 'article_reasoning_effort' not in base_generation:")
        edit(gen/'study_sources.py', '"iter002-continuation60-v1"', '"'+CONTROL+'"')
        edit(gen/'study_sources.py', '"iter034b-commission60-v1"', '"'+FRESH+'"')
        edit(gen/'study_sources.py', 'if r["origin"] == "human"]',
             'if r["origin"] == "human" and r["source_id"] in expected]')
    else:
        edit(inherited, "if k != 'article_reasoning_effort'",
             "if k not in ('article_reasoning_effort', 'article_sampling')")
    code = checkout/'pipeline/iteration.py'
    edit(code, '                        with span("pipeline.measure"):',
         '                        from research_protocol.night_gate import slot\n'
         '                        with (nullcontext() if args.synthetic else slot(workspace)), span("pipeline.measure"):')


def isolate_screening(checkout):
    """The live admission rule includes historical exceptions, as does the independent replay."""
    gen = checkout/"generation"
    shutil.copyfile(gen/"screening.py",gen/"study_screening.py")
    shutil.copyfile(ROOT/"generation/screening.py",gen/"screening.py")
    edit(gen/"runner.py", "from .screening import summary_length_screening",
         "from .study_screening import summary_length_screening")


def reuse_writer(checkout, pair, parent, module):
    """Keep the original brief, roster, scheduler and measurement parent."""
    wide(checkout, "wide-low", inherit=True)
    isolate_screening(checkout)
    save(checkout/"prompts/pair.json", pair)
    inherited = checkout/"generation/study_inherit.py"
    edit(inherited, 'STRICT = "iter034-commission60-v1"',
         'from research_protocol.'+module+' import valid_writer\n\nSTRICT = "'+parent+'"')
    edit(inherited, "              and current['pair']['article'] == snap['pair']['article']",
         "              and valid_writer(current['pair'], snap['pair'])")
    old = inherited.read_text(encoding="utf-8")
    edit(inherited, old[old.index("        base_generation ="):old.index("        check(dict(cfg,")],
         '        base_generation = cfg["generation"]\n')
    discovery_order(checkout)


def fixed_writer(checkout, mode):
    reuse_writer(checkout,proposal(mode),ASSIGNMENT_PARENT,'assignment')


def editing(checkout):
    reuse_writer(checkout,edition.proposal(),ASSIGNMENT_PARENT,"edition")
    gen = checkout/"generation"
    shutil.copyfile(MODULE/"draft_render.py",gen/"study_render.py")
    edit(gen/"study_inherit.py", "    return index\n",
         "    from .study_render import stamp\n    stamp(out)\n    return index\n")


def workshop_arm(checkout, mode):
    pair = workshop.proposal(mode)
    gen = checkout/"generation"
    if mode==workshop.EXAMPLE:
        reuse_writer(checkout,pair,workshop.PARENT,"workshop")
    else:
        plain(checkout,"plain-low",inherit=False)
        isolate_screening(checkout)
        save(checkout/"prompts/pair.json",pair)
        discovery_order(checkout)
    shutil.copyfile(MODULE/"workshop_render.py",gen/"study_render.py")
    edit(gen/"runner.py",'"fresh600-v1"','"refresh240-v1"')
    edit(gen/"runner.py","    return Session(sources, output_dir, config, frozen, transport, progress).run()",
         '''    if not synthetic:
        from .study_render import stamp
        stamp(output_dir,frozen["pair"])
    return Session(sources, output_dir, config, frozen, transport, progress).run()''')


def serial_writing(checkout):
    """Use the same scheduler, production lock, journal and inherited brief for both turns."""
    reuse_writer(checkout,serial.proposal(),ASSIGNMENT_PARENT,"serial")
    gen = checkout/"generation"
    shutil.copyfile(MODULE/"serial_render.py",gen/"study_render.py")
    edit(gen/"study_inherit.py",'check(job.name == "article" and (job.sid, "summary") in index',
         'check(job.name in ("opening","article") and (job.sid, "summary") in index')
    runner = gen/"runner.py"
    edit(runner,'        summary = self.rows[sid].get("summary") if stage == "article" else None',
         '        from .study_render import payload_for')
    edit(runner,'            payload = request(self.config, self.pair[stage], stage, source, summary)',
         '            payload = payload_for(request,self.config,self.pair,stage,source,self.rows[sid])')
    edit(runner,'    def accept(self, job, response):','''    def accept(self, job, response):
        if job.name in ("opening","article"):
            from .study_render import accept_piece
            return accept_piece(self,job,response)''')
    edit(runner,'                self.stage(job.sid, "article")','                self.stage(job.sid, "opening")')
    edit(checkout/"pipeline/segment_source.py",'        for key in ("summary_meta", "article_meta"):',
         '''        from generation.study_render import verify_delivery
        verify_delivery(parent,article)
        for key in ("summary_meta", "article_meta"):''')


def crossed(checkout, mode):
    """Keep the original message conventions of each stage under common settings."""
    pair = stage_proposal(mode, read(ROOT/"prompts/pair.json"))
    parent = DESIGN[mode][3]
    gen = checkout/"generation"
    if parent:
        reuse_writer(checkout,pair,parent,"stage_design")
        # A terminally excluded brief must stay excluded in the paired arm.
        # Require a matching original failure before replaying that outcome.
        edit(gen/"study_inherit.py", '        for source in snap["sources"]:',
             '        cohort = {d["source_id"]:d for d in parent.json("cohort.json")}\n'
             '        for source in snap["sources"]:')
        edit(gen/"study_inherit.py", '''and reply["meta"]["finish_reason"] == 'stop',''',
             '''and (reply["meta"]["finish_reason"] == 'stop' or
                           (stage=="summary" and cohort[sid]["status"]=="excluded" and
                            cohort[sid]["reason"].startswith("summary_") and
                            cohort[sid]["summary_meta"]==reply["meta"])),''')
    else:
        wide(checkout,"wide-low",inherit=False)
        isolate_screening(checkout)
        discovery_order(checkout)
        save(checkout/"prompts/pair.json",pair)
    shutil.copyfile(MODULE/"stage_render.py",gen/"study_render.py")
    edit(gen/"runner.py", '"fresh600-v1"', '"refresh240-v1"')


def extracted(checkout, mode):
    """Reuse SaT only on H. Use the same assignment order in both arms."""
    gen = checkout/"generation"
    pair = extract_proposal(mode)
    if mode=="task-extract":
        reuse_writer(checkout,pair,TASK,"extract_plan")
    else:
        plain(checkout,"plain-rewrite")
        save(checkout/"prompts/pair.json",pair)
        defaults = gen/"defaults.json"
        # Mirror V44's explicit author effort in the manifest too.
        save(defaults,dict(read(defaults),article_reasoning_effort="low"))
        edit(gen/"protocol.py", '        body["max_completion_tokens"] = config["article_max_completion_tokens"]',
             '        if config["article_reasoning_effort"] != config["reasoning_effort"]:\n'
             '            raise ValueError("Mismatched author reasoning")\n'
             '        body["max_completion_tokens"] = config["article_max_completion_tokens"]')
        edit(gen/"runner.py", "The entire source is the one and only model input.",
             "Supply extracted material without a prior model request.")
        cache = gen/"study_sources.py"
        edit(cache,'"iter002-continuation60-v1"','"'+ASSIGNMENT_PARENT+'"')
        edit(cache,'"iter034b-commission60-v1"','"'+TASK+'"')
        edit(cache,'    # Some first-pass records may already have been copied from the original strict arm.\n'
             '    # There is no shared checkpoint between that arm and the independent V2 control.\n','')
        discovery_order(checkout)
    render = gen/"study_render.py"
    edit(render, '    body = form["text"].format(text=material, words=len(source["text"].split()))',
         '    if stage=="article":\n'
         '        from .passages import assemble\n'
         '        material = assemble(form,source,summary)\n'
         '    body = form["text"].format(text=material, words=len(source["text"].split()))')
    edit(render, '    payload = request(snap["config"], pair["article"], "article", dict(source, text=text))',
         '    from .passages import archived_spans\n'
         '    payload = request(snap["config"], pair["article"], "article",\n'
         '                      dict(source,text=text,_verified_spans=archived_spans(parent,text)))')


def prospective(checkout, mode):
    """New authors and briefs. No reuse of an old summary, response or H measurement."""
    plain(checkout, 'plain-low', inherit=False)
    name, panel, first = (REFRESHED if mode in REFRESHED else PROSPECTIVE)[mode]
    path = checkout / "prompts/pair.json"
    pair = read(path)
    if first is not None:
        pair["summary"] = read(MODULE / first)
    hypothesis = {
        None: "Evaluate a self-contained writing assignment on unseen source groups.",
        "materials.json": "A task with linked working notes can retain the concrete subject and task "
                          "while supporting independent exposition.",
        "colleague.json": "A concise handover including evidenced writing conventions can improve topic and "
                          "register coverage without giving the author the original prose.",
        "task_only.json": "Test whether the specific task and audience alone suffice without working notes.",
    }[first]
    save(path, dict(pair, id="scidat-" + name, panel=panel, first_stage=first or "commission.json",
                    hypothesis=hypothesis,
                    delta="Fresh production. Keep V38 writer messages, deadlines and reasoning. "
                          "Order initial requests by a fixed digest of source ID."))
    discovery_order(checkout)
    if mode in REFRESHED:
        edit(checkout/"generation/runner.py", '"fresh600-v1"', '"refresh240-v1"')


def discovery_order(checkout):
    # The frozen input list is sorted by language and length block. Break that dependence
    # for the first requests, but return the release rows in the original order as usual.
    runner = checkout / "generation/runner.py"
    edit(runner, '            for sid, source in self.sources.items():',
         '''            for sid in sorted(self.sources, key=lambda x:digest(["fresh600-v1", x])):
                source = self.sources[sid]''')
    edit(runner, '        return list(self.rows.values())',
         '        return [self.rows[sid] for sid in self.sources]')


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
    if mode in ("frozen", "replication-control"):
        offline(dst)
    elif mode in workshop.ARMS:
        workshop_arm(dst,mode)
    elif mode==edition.MODE:
        editing(dst)
    elif mode==serial.MODE:
        serial_writing(dst)
    elif mode in DESIGN:
        crossed(dst, mode)
    elif mode in PROSPECTIVE or mode in REFRESHED:
        prospective(dst, mode)
    elif mode in FIXED:
        fixed_writer(dst, mode)
    elif mode in EXTRACT:
        extracted(dst,mode)
    elif mode in NIGHT:
        night(dst, mode)
    elif mode in SPECIALIST:
        specialist(dst, mode)
    elif mode == 'evidence':
        evidence(dst)
    elif mode == 'replication':
        plain(dst, 'plain-low', inherit=False)
    elif mode.startswith("plain-"):
        plain(dst, mode)
    elif mode.startswith("wide-"):
        wide(dst, mode)
    elif mode == 'author-max':
        author_max(dst)
    elif mode == 'continuation':
        continue_commission(dst)
    else:
        live(dst, mode)
    if indexed:
        fast_dictionary(dst)
    # Only tracked code and explicit source modules are allowed in the local implementation commit.
    subprocess.run(["git", "add", "-u", "--", "generation", "transforms", "prompts", "pipeline"],
                   cwd=dst, check=True)
    name = "study_frozen.py" if mode in ("frozen", "replication-control") else "study_render.py"
    subprocess.run(["git", "add", "--", "generation/" + name], cwd=dst, check=True)
    if (dst/"generation/study_screening.py").is_file():
        subprocess.run(["git", "add", "--", "generation/study_screening.py"], cwd=dst, check=True)
    if mode==workshop.EXAMPLE or (mode in DESIGN and DESIGN[mode][3]) or mode in ("task-extract",edition.MODE,serial.MODE) or mode in FIXED or mode in SPECIALIST or mode in NIGHT or mode in (
            'continuation', 'author-max', 'wide-max', 'wide-low', 'plain-max', 'plain-low'):
        subprocess.run(["git", "add", "--", "generation/study_inherit.py"], cwd=dst, check=True)
    if mode=="extract-only" or mode in SPECIALIST or mode in NIGHT or mode.startswith("plain-") or mode == 'evidence':
        subprocess.run(["git", "add", "--", "generation/study_sources.py"], cwd=dst, check=True)
    # This private derivative has the same owner as its pinned source revision.
    owner = subprocess.check_output(
        ["git", "show", "-s", "--format=%an%x00%ae", ref], cwd=dst, text=True
    ).strip().split("\0")
    if len(owner) != 2 or not all(owner):
        raise ValueError("Missing source owner")
    env = os.environ.copy()
    for role in ("AUTHOR", "COMMITTER"):
        env["GIT_" + role + "_NAME"], env["GIT_" + role + "_EMAIL"] = owner
    subprocess.run(["git", "commit", "-qm", "Materialize " + ARMS[mode] + " from " + ref],
                   cwd=dst, env=env, check=True)
    # This checkout is private, even its remote points only to a local repository.
    (dst / ".runtime").symlink_to((root / "release-validation/.runtime").resolve(strict=True))
    if mode not in ("frozen", "replication-control"):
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
