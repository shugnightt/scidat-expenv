"""Report explicit layout cues and isolate their E5 effect without changing any scored corpus."""
import argparse
from collections import Counter
import os
from pathlib import Path
import re
import sys

import numpy as np

HEADING = re.compile(r"(?<!\S)#{1,6}(?=\s+\S)")
BOLD = re.compile(r"\*\*([^*]{1,250})\*\*")
PATTERNS = dict(heading=HEADING, bold=BOLD,
                rule=re.compile(r"(?<!\S)(?:---|\*\*\*)(?=\s|$)"),
                columns=re.compile(r"\|[^|]*\|[^|]*\|"),
                link=re.compile(r"\[[^]]{1,100}\]\(http", re.I),
                chat=re.compile(r"^(?:конечно|вот (?:подготов|анализ|текст|ваш|готов|вариант)|"
                                r"здравствуйте|хорошо[,!]|here (?:is|are)|certainly|sure[!,]|below is|"
                                r"i (?:have|will)|as requested)", re.I))


def flags(text):
    fields = {k: len(regex.findall(text)) for k, regex in PATTERNS.items()}
    return dict(fields, narrow=bool(fields['heading'] or fields['bold']), any_flag=any(fields.values()))


def project(text):
    if text is None:
        return None
    # Intentionally keep rules, tables, links, lists and conversational phrases.
    temp = HEADING.sub("", text)
    def boundary(match):
        body = match[1]
        left = match.string[max(match.start()-1, 0):match.start()]
        right = match.string[match.end():match.end()+1]
        before = ' ' if re.fullmatch(r'\w\w', left + body[:1]) or left == '*' else ''
        after = ' ' if re.fullmatch(r'\w\w', body[-1:] + right) else ''
        return before + body + after
    temp = BOLD.sub(boundary, temp)
    out = temp if temp == text else " ".join(temp.split())
    if re.findall(r"\w+", text) != re.findall(r"\w+", out):
        raise ValueError("A lexical boundary changed")
    return out


def describe(rows):
    results = {}
    for lang in ('ALL', 'ru', 'en'):
        for label in ('human', 'generated'):
            subset = [r for r in rows if r["origin"] == label and (lang == "ALL" or r['lang'] == lang)]
            summary = dict(n=len(subset), **{k:sum(bool(r['markers'][k]) for r in subset)
                           for k in (*PATTERNS, 'narrow', 'any_flag')})
            results[lang + '/' + label] = summary
            print(lang, label, *(f"{k}={summary[k]}" for k in ('n', 'heading', 'bold', 'narrow', 'chat', 'any_flag')),
                  flush=True)
    return results


def contrast(rows):
    from measurement.bootstrap import draws_for, BOOTSTRAP_SEED, REPEATS
    from measurement.statistics import index_shuffle
    from .assessment import ensure
    out = {}
    for lang in ('ALL', 'ru', 'en'):
        subset = [r for r in rows if r['official'] and (lang == 'ALL' or lang == r['lang'])]
        ids = sorted({r['source_id'] for r in subset})
        sides = {o:{r['source_id']:r for r in subset if r['origin'] == o} for o in ('human','generated')}
        ensure(all(set(x) == set(ids) for x in sides.values()), "Unbalanced pair set")
        if len(ids) < 2:
            continue
        counts = draws_for([sides['human'][i] for i in ids], REPEATS, BOOTSTRAP_SEED)
        weights = np.vstack((np.ones((1, len(ids))), counts))
        records, effect = {}, {}
        for variant in ('as_is', 'no_markers'):
            means = []
            for side in sides.values():
                array = np.array([side[i][variant]['perturbation'] for i in ids], dtype=float)
                means.append(weights @ array / len(ids))
            ensure(np.all(np.asarray(means) > 0), "No distance on one side")
            d = np.log(means[0]) - np.log(means[1])
            effect[variant] = d
            kl = index_shuffle([dict(r, shuffle=r[variant]['shuffle']) for r in subset])['value']
            records[variant] = dict(delta=float(d[0]), means=[float(m[0]) for m in means], kl_shuffle=kl)
        gap = effect["no_markers"] - effect["as_is"]
        reduced = abs(effect["as_is"]) - abs(effect["no_markers"])
        out[lang] = dict(n=len(ids), scores=records, change=float(gap[0]), abs_gain=float(reduced[0]),
                         change_interval=np.quantile(gap[1:], [.025,.975]).tolist(),
                         gain_interval=np.quantile(reduced[1:], [.025,.975]).tolist())
        print('effect', lang, len(ids), *(round(records[k]['delta'], 6) for k in records),
              'change', round(gap[0],6), np.quantile(gap[1:],[.025,.975]).round(6).tolist(),
              'shuffle', *[round(records[k]['kl_shuffle'], 6) for k in records], flush=True)
    return out


def analyze(root, name, project_changes):
    from contextlib import ExitStack
    import csv
    from io import StringIO
    from pipeline.io import canonical, hexdigest, filehash, save, read, identifier, lock
    from pipeline.segment_source import open_parent
    from measurement.engine import configuration, shifts, checkpoint, digest
    from measurement.encoders import encoder
    from .assessment import ensure
    output = root / 'assessment/format-v1' / name
    archive = root / "lab/exports" / (identifier(name) + '.zip')
    code = filehash(Path(__file__))
    with lock(output / '.lock'), open_parent(archive) as parent, ExitStack() as stack:
        ensure(not parent.conditions['synthetic'] and parent.run_id == name, "Wrong release")
        cfg = configuration(parent.conditions['settings'])
        sources = {r["source_id"]:r for r in parent.json("cohort.json")}
        inputs = {r["source_id"]:r for r in parent.json("input/manifest.json")["documents"]}
        members = {d["source_id"]:d["status"] == "ok" for d in csv.DictReader(
            StringIO(parent.bytes('tables/memberships.csv').decode('utf-8-sig')))}
        measurements = parent.json("measurements.json")
        observations = []
        model = None
        for seq, row in enumerate(measurements):
            key, label = row['source_id'], row['origin']
            field = 'article' if label == 'generated' else 'source'
            ref = sources[key]
            text = parent.bytes(ref[field + "_path"]).decode()
            ensure(hexdigest(text.encode()) == row["text_sha256"] == ref[field + "_sha256"], 'Text mismatch')
            item = dict(source_id=key, origin=label, lang=row['lang'], official=members[key],
                        quintile=inputs[key]['quintile'], text_sha256=row['text_sha256'], markers=flags(text),
                        as_is={k:row[k] for k in ('perturbation','shuffle')})
            observations.append(item)
            if not project_changes:
                continue
            trace = parent.json('transformations/' + row['transformation_signature'] + '.json')
            seal = trace.pop('payload_sha256')
            ensure(hexdigest(canonical(trace)) == seal and trace['signature'] == row['transformation_signature']
                   and all(trace[k] == row[k] for k in ('source_id', 'origin', 'text_sha256', 'lang')), "Bad operators")
            old = {k: trace[k] for k in ('perturbed','shuffled')}
            for k, s in old.items():
                ensure(s is not None and hexdigest(s.encode()) == trace[k + '_sha256'], "Changed transformation")
            value = project(text)
            revised = {k: project(t) for k, t in old.items()}
            item.update(removed=len(text)-len(value), projected_sha256=hexdigest(value.encode()),
                        transformed={k:hexdigest(v.encode()) for k, v in revised.items()})
            if value == text and old == revised:
                item['no_markers'] = item['as_is']
                continue
            def calculate():
                nonlocal model
                if model is None:
                    model = stack.enter_context(encoder("text", cfg, False))
                return shifts(model, value, revised)
            dep = digest([code, row['measurement_signature'], row['transformation_signature'],
                          item['projected_sha256'], item['transformed']])
            outcome = checkpoint(output / "checkpoints", dep, dep, calculate)
            for k, v in dict(original=value, **revised).items():
                cov = outcome['e5_coverage'][k]
                ensure(cov['input_sha256'] == hexdigest(v.encode()) and
                       cov['tokens_covered'] == cov['n_tokens'], "Incomplete contrast")
            item['no_markers'] = {k:outcome[k] for k in item['as_is']}
            if seq % 2:
                print("measured", seq + 1, len(measurements), flush=True)
        ensure(Counter(i["source_id"] for i in observations) ==
               Counter({k:2 for k,r in sources.items() if r['status']=='ok'}), "Missing pair")
        result = dict(lineage=parent.lineage, records=observations, code_sha256=code, census=describe(observations))
        if project_changes:
            result["effects"] = contrast(observations)
        save(output / ('contrast.json' if project_changes else 'census.json'), result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("name")
    parser.add_argument("--contrast", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    checkout = (root / "code" / args.name).resolve(strict=True)
    if checkout.parent != (root / "code").resolve(strict=True):
        raise ValueError('Unexpected checkout')
    sys.path.insert(0, str(checkout))
    os.chdir(checkout)
    os.umask(0o077)
    import run
    run.runtime_environment(False)
    analyze(root, args.name, args.contrast)


if __name__ == '__main__':
    main()
