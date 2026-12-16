"""Bind replay writing contexts to verified, private parent archives.

Only messages() and its standard-library helpers are used in a generation
checkout. Accessing ARMS explicitly loads the historical template builders.
"""

_BASE = "replay16-v42-80-v1"
_TASK = "replay16-v44-80-v1"
_NEED = {
    "v49": (_BASE, _TASK),
    "v50": (_BASE,),
    "v56": (_BASE, _TASK),
    "v58": (_BASE,),
    "v59": (_BASE,),
}


def _arms():
    from . import edition, extract_plan, workshop

    def arm(proposal, note, review=False):
        # The extract-only auxiliary fields are used when sealing the material.
        author = {lang: dict(system=f["system"], text=f["text"])
                  for lang, f in proposal["article"].items()}
        entry = dict(kind="summary" if review else "direct", article=author,
                     first="low", writer="low", note=note)
        if review:
            entry["summary"] = proposal["summary"]
        return entry

    return {
        "v49": arm(extract_plan.proposal("task-extract"),
                   "Frozen V44 brief and literal source passages selected with V42 SaT boundaries."),
        "v50": arm(extract_plan.proposal("extract-only"),
                   "Same V42 source passages as V49, no intermediate assignment."),
        "v56": arm(edition.proposal(),
                   "V42 assignment with V42 and V44 drafts, not two draws on one assignment."),
        "v58": arm(workshop.proposal("reference-work"),
                   "V42 assignment with one disjoint example matched on language, role and length quintile."),
        "v59": arm(workshop.proposal("refereed"),
                   "Review V42 assignment and draft against the source, then revise without the source.", True),
    }


def __getattr__(name):
    if name == "ARMS":
        return _arms()
    raise AttributeError(name)


def _check(condition, reason):
    if not condition:
        raise ValueError(reason)


def _sha(data):
    import hashlib
    return hashlib.sha256(data).hexdigest()


def _canonical(value):
    import json
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode()


def _digest(value):
    return _sha(_canonical(value))


def _reference_map(targets, examples):
    """Match without replacement. Never relax language, role or length stratum."""
    from collections import defaultdict

    def groups(roles, tag, counts):
        cells = defaultdict(list)
        for sid, row in roles.items():
            _check(row["group"] == sid, "Not a single-source group")
            cells[row["lang"], row["quintile"], row["role"]].append(sid)
        expected = {(lang, q, role): count for lang in ("ru", "en") for q in range(1, 6)
                    for role, count in zip(("train", "validation", "internal_test"), counts, strict=True)}
        _check({k: len(v) for k, v in cells.items()} == expected, "Unexpected reference strata")
        return {k: sorted(ids, key=lambda sid: (_digest(["reference-v1", tag, sid]), sid))
                for k, ids in cells.items()}

    _check(targets.keys().isdisjoint(examples) and
           len({r["h"] for r in (*targets.values(), *examples.values())}) == 320,
           "Overlap or duplicate in the reference panels")
    a = groups(targets, "task", (6, 1, 1))
    b = groups(examples, "example", (20, 2, 2))
    return {sid: b[k][i] for k, group in a.items() for i, sid in enumerate(group)}


def _order(roles):
    """Alternate the two drafts after the historical language-specific hash sort."""
    result = {}
    for lang in ("ru", "en"):
        ids = sorted((i for i in roles if roles[i]["lang"] == lang),
                     key=lambda i: (_digest(["edition-56", lang, i]), i))
        _check(len(ids) == 40, "Unexpected draft panel")
        result.update({sid: list(_NEED["v56"][::(-1 if i % 2 else 1)]) for i, sid in enumerate(ids)})
    return result


def _record(parent, name):
    item = parent.json(name)
    _check(_digest(item["record"]) == item["sha256"], "Damaged generation record")
    return item["record"]


def _brief(parent, sid, snapshot):
    prefix = "generation/documents/" + _sha(sid.encode()) + "/summary/"
    request = _record(parent, prefix + "request.json")
    key = _digest(dict(snapshot_sha256=snapshot, source_id=sid, stage="summary",
                       request_sha256=_digest(request["payload"])))
    _check(request["stage"] == "summary" and request["source_id"] == sid and
           request["stage_sha256"] == key, "Mismatched first-stage request")
    names = sorted(p for p in parent.files if p.startswith(prefix + "attempt-") and p.endswith(".json"))
    _check(names, "Missing first-stage attempts")
    for n, name in enumerate(names, 1):
        row = _record(parent, name)
        valid = ("succeeded",) if n == len(names) else ("failed", "started", "rejected")
        _check(name == f"{prefix}attempt-{n:06d}.json" and row["stage_sha256"] == key and
               row["attempt"] == n and row["state"] in valid, "Invalid first-stage journal")
    reply = row["response"]
    text = reply["normalized"]
    _check(text and text == " ".join(reply["raw"].split()) and
           reply["meta"]["finish_reason"] == "stop" and reply["meta"]["status"] == "complete",
           "Missing or incomplete assignment")
    return text


def _validate(parent, run, manifest, roles):
    _check(parent.run_id == run and not parent.conditions["synthetic"] and
           parent.lineage["input_manifest_sha256"] == manifest, "Wrong parent archive")
    rows = parent.json("cohort.json")
    cohort = {r["source_id"]: r for r in rows}
    _check(len(cohort) == len(rows) == 80 and cohort.keys() == roles.keys(), "Incomplete parent roster")
    for sid, role in roles.items():
        row = cohort[sid]
        _check(row["lang"] == role["lang"] and row["duplicate_group"] == role["group"] and
               row["source_sha256"] == role["h"], "Parent source changed")
    return cohort


def _draft(parent, row):
    _check(row["status"] == "ok" and row["article_meta"]["status"] == "complete" and
           row["article_meta"]["finish_reason"] == "stop" and
           row["article_path"] == "corpus/" + row["source_id"] + ".txt", "Unusable draft")
    data = parent.bytes(row["article_path"])
    _check(_sha(data) == row["article_sha256"] and data.strip(), "Changed or empty draft")
    return data.decode()


def _data(root, key):
    from contextlib import ExitStack
    from pathlib import Path
    from generation import passages
    from pipeline.io import filehash
    from pipeline.iteration import sources_from
    from pipeline.segment_source import open_parent
    from . import extract_plan, replay_input, workshop

    roles = replay_input.verify(root)
    panel = root / "datasets" / replay_input.PANEL
    manifest = filehash(panel / "manifest.json")
    templates = _arms()[key]
    proof = dict(schema=1, key=key, manifest=manifest, assignments={}, parents={},
                 forms={stage: {lang: _digest(form) for lang, form in templates[stage].items()}
                        for stage in ("article", "summary") if stage in templates})
    if key in ("v49", "v50"):
        sources = {r["source_id"]: r["text"] for r in sources_from(panel)[1]}
        mode = "task-extract" if key == "v49" else "extract-only"
        extracts = extract_plan.proposal(mode)["article"]
        proof.update(selector=filehash(Path(passages.__file__)), extract_templates=_digest(extracts))
    elif key == "v56":
        order = _order(roles)
    elif key == "v58":
        references, examples, proof["exemplars"] = workshop.registered(root, workshop.EXEMPLARS)
        mapping = _reference_map(roles, references)

    with ExitStack() as stack:
        parents, cohorts = {}, {}
        for run in _NEED[key]:
            parent = stack.enter_context(open_parent(root / "lab/exports" / (run + ".zip")))
            cohorts[run] = _validate(parent, run, manifest, roles)
            proof["parents"][run] = parent.lineage
            parents[run] = parent
        if key != "v50":
            origin = _TASK if key == "v49" else _BASE
            snapshot = _digest(_record(parents[origin], "generation/snapshot.json"))
            proof.update(brief_parent=origin, snapshot=snapshot)
        for sid, role in roles.items():
            args, links = {}, {}
            if key != "v50":
                brief = _brief(parents[origin], sid, snapshot)
                _check(len(brief) == cohorts[origin][sid]["summary_chars"], "Wrong brief length")
                links["brief_sha256"] = _sha(brief.encode())
            if key in ("v49", "v50"):
                text = sources[sid]
                _check(_sha(text.encode()) == role["h"], "Changed source")
                spans = passages.archived_spans(parents[_BASE], text)
                links.update(spans_sha256=_digest(spans), selected=passages.select(text, spans))
                args["text"] = passages.assemble(extracts[role["lang"]], dict(text=text, _verified_spans=spans),
                                                 brief if key == "v49" else None)
            elif key == "v56":
                first, second = order[sid]
                links["order"] = order[sid]
                args.update(text=brief, first=_draft(parents[first], cohorts[first][sid]),
                            second=_draft(parents[second], cohorts[second][sid]))
            elif key == "v58":
                ref = mapping[sid]
                _check(_sha(examples[ref].encode()) == references[ref]["h"], "Changed example")
                links.update(reference=ref, example=references[ref])
                args.update(text=brief, example=examples[ref])
            else:
                args.update(brief=brief, draft=_draft(parents[_BASE], cohorts[_BASE][sid]))
            links["arguments_sha256"] = {name: _sha(text.encode()) for name, text in args.items()}
            proof["assignments"][sid] = dict(role=role, args=args, links=links)
    return proof


def _path(root, key):
    _check(key in _NEED, "Unknown replay context")
    path = root / "replay16" / "inputs" / (key + ".json")
    _check(path.resolve() == path and not path.is_symlink(), "Invalid private context path")
    return path


def prepare(root, key, checkout):
    """Seal once. No context or document is written to the code checkout."""
    import os
    from pathlib import Path
    from tempfile import NamedTemporaryFile

    path = _path(Path(root).resolve(strict=True), key)
    _check(not path.is_relative_to(Path(checkout).resolve()), "Context inside checkout")
    payload = _canonical(_data(Path(root).resolve(strict=True), key))
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    # A partial write is never visible to another worker. A restart can only
    # reuse byte-identical inputs even if two processes prepare at once.
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        with temp.open("wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            if os.name == "nt":
                os.rename(temp, path)  # Atomic, fails if the destination exists on Windows.
            else:
                os.link(temp, path)
        except FileExistsError:
            _check(path.is_file() and not path.is_symlink() and path.read_bytes() == payload,
                   "Replay context already sealed with different inputs")
    finally:
        temp.unlink(missing_ok=True)
    return _sha(payload)


def messages(key, template, source, sha256, summary=None):
    """Render a single language form. Only the V59 referee may see the full H."""
    import json
    import os
    from pathlib import Path

    lab = Path(os.environ["SCIDAT_PARENT_WORKSPACE"]).resolve(strict=True)
    _check(lab.name == "lab", "Missing lab workspace")
    payload = _path(lab.parent, key).read_bytes()
    _check(_sha(payload) == sha256, "Context checksum mismatch")
    data = json.loads(payload)
    _check(data["schema"] == 1 and data["key"] == key, "Wrong context")
    lang, sid, raw = source["lang"], source["source_id"], source["text"]
    row = data["assignments"].get(sid)
    _check(row and row["role"]["lang"] == lang and row["role"]["group"] == sid and
           row["role"]["h"] == _sha(raw.encode()), "Wrong source for context")
    args = row["args"]
    if key == "v59":
        _check(summary is None or (isinstance(summary, str) and summary.strip()), "Empty review")
    else:
        _check(summary is None, "Unexpected intermediate response")
    reviewer = key == "v59" and summary is None
    stage = "summary" if reviewer else "article"
    _check(_digest(template) == data["forms"][stage][lang], "Wrong language or stage template")
    if key == "v59":
        args["text"] = raw if reviewer else summary
    body = template["text"].format(**args, words=len(raw.split()))
    return [dict(role="system", content=template["system"]), dict(role="user", content=body)]
