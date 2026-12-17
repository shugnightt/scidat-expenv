"""Private intake for two 750+750 groups and a disjoint, replay-only 2+2 pilot.

Run on the research server from the pinned checkout. Do not select or replace
sources according to generation outcomes. Keep the parent length strata.
"""
from collections import Counter, defaultdict
from pathlib import Path
import zipfile
import json

from pipeline.io import canonical, filehash, hexdigest, lock, read
from . import fresh_input as fresh
from . import replay_input as replay

PILOT = 'night18-pilot-v1'
PANEL = 'fresh3000-night18-v1'
DESIGN = fresh.Intake('fresh3000-20261218-v1', 2026121801, ((PANEL, 300, 30),),
                      replay.REPLAY.prior + ((replay.REPLAY.name, (replay.PANEL,)),))
BLOCKS = tuple(f'night18-b{i:02d}-v1' for i in range(1, 31))
PER_CELL = {'train': 8, 'validation': 1, 'internal_test': 1}
SHA256 = '2ebbd8755fdfa555b04dffd067594bdbcc2b2e1e1d5d2437547808e434ba39bc'
MANIFEST_SHA256 = 'aeca902cc599aa721514f55094bdac973af4076ea986d94b74b4226e1f35c911'
# fresh_input.admit rebuilds the language counts in first-occurrence order
# on the partition (EN, RU), unlike the package header (RU, EN).
PANEL_SHA256 = 'a0abd7ca3e6246b3ace3aeb2941aef9c38164744f6a72371206f8fb9b27350b4'
ROLES_SHA256 = '0bb661338f07b3fb2c05af56bd6933c0baa65dd61d1aa207af01b805137041b1'
check = fresh.check


def _rank(tag, row):
    return hexdigest(canonical([DESIGN.name, DESIGN.seed, tag, row['source_id']]))


def _write(root, parent, name, rows, info):
    from pipeline.iteration import sources_from

    folder = root / 'datasets' / name
    chosen = sorted(rows, key=lambda d: _rank(name + ':order', d))
    docs = [{k: v for k, v in d.items() if k != 'text'} for d in chosen]
    selection = dict(mode='night18_partition_v1', parent=parent, seed=DESIGN.seed,
                     manifest_sha256=filehash(root / 'datasets' / parent / 'manifest.json'),
                     roles_sha256=read(root / 'checks' / (parent + '.json'))['roles_sha256'],
                     replacements=False, reserved_test_split_excluded=True, **info)
    m = dict(schema_version=1, dataset_id=name, count=len(docs), documents=docs,
             languages=dict(Counter(d['lang'] for d in docs)), selection=selection)
    for d in chosen:
        fresh.write_once(folder / d['path'], d['text'].encode())
    fresh.write_once(folder / 'manifest.json', fresh.serialize(m))
    check(sources_from(folder) == (m, chosen), 'Panel readback mismatch')
    return filehash(folder / 'manifest.json')


def pilot(root: Path) -> str:
    """Two previously opened training originals per language, short and long."""
    from pipeline.iteration import sources_from

    with lock(root / 'checks' / (PILOT + '.lock')):
        roles = replay.verify(root)
        _, rows = sources_from(root / 'datasets' / replay.PANEL)
        chosen = []
        for lang in ('ru', 'en'):
            for q in (1, 5):
                group = [d for d in rows if d['lang'] == lang and d['quintile'] == q
                         and roles[d['source_id']]['role'] == 'train' and d['is_test'] is False]
                check(len(group) == 6, 'Unexpected pilot stratum')
                chosen.append(min(group, key=lambda d: _rank(PILOT, d)))
        digest = _write(root, replay.PANEL, PILOT, chosen,
                        dict(pilot=True, training_only=True, chosen_quintiles=[1, 5]))
        fresh.write_once(root / 'checks' / (PILOT + '.json'),
                         fresh.serialize(dict(manifest_sha256=digest, n=4, pilot=True)))
    return PILOT


def _validate(docs):
    grouped, roles = fresh.partition(docs, DESIGN)
    for language in DESIGN.expected:
        rows = sorted((d for d in docs if d['lang'] == language),
                      key=lambda d: (d['chars'], d['source_id']))
        check(len(rows) == 1500 and all(type(d['quintile']) is int and
              d['quintile'] == 1 + i // 300 for i, d in enumerate(rows)),
              'Invalid original length strata')
    return grouped[PANEL], roles


def _accepted(root):
    from pipeline.iteration import sources_from

    folder = root / 'datasets' / PANEL
    manifest, rows = sources_from(folder)
    ordered, roles = _validate(manifest['documents'])
    receipt = read(root / 'checks' / (DESIGN.name + '.json'))
    meta = read(root / 'checks' / (PANEL + '.json'))
    expected = dict(mode='fresh_partition_v1', parent=DESIGN.name,
                    manifest_sha256=MANIFEST_SHA256, reserved_test_split_excluded=True,
                    protocol=fresh.code_hash())
    check(manifest['dataset_id'] == PANEL and manifest['selection'] == expected
          and ordered == manifest['documents'] and len(rows) == 3000
          and receipt['package_sha256'] == SHA256 and receipt['panel_sha256'] == MANIFEST_SHA256
          and receipt['code'] == fresh.code_hash() and receipt['roles'] == roles
          and receipt['panels'] == {PANEL: meta}
          and meta['manifest_sha256'] == PANEL_SHA256 and meta['roles_sha256'] == ROLES_SHA256
          and meta == dict(manifest_sha256=filehash(folder / 'manifest.json'), n=3000,
                           languages=DESIGN.expected, package_sha256=SHA256,
                           roles_sha256=hexdigest(canonical(roles))), 'Night intake seal mismatch')
    hashes = {v['h'] for v in roles.values()}
    for previous, parents in DESIGN.prior:
        old = read(root / 'checks' / (previous + '.json'))
        check(set(old['panels']) == set(parents) and roles.keys().isdisjoint(old['roles'])
              and hashes.isdisjoint(v['h'] for v in old['roles'].values()), 'Intake overlap')
        for key in parents:
            check(receipt['parents'][key] == old['panels'][key]['manifest_sha256']
                  == filehash(root / 'datasets' / key / 'manifest.json'), 'Parent changed')
    return rows, roles


def admit_night(root: Path, archive: Path) -> None:
    """Verify the exact, fixed intake before using the standard server importer."""
    check(archive.name == DESIGN.name + '.zip' and filehash(archive) == SHA256,
          'Wrong package or failed transfer')
    with lock(root / 'checks' / (DESIGN.name + '.lock')):
        with zipfile.ZipFile(archive) as z:
            raw = z.read(DESIGN.name + '/manifest.json')
            check(hexdigest(raw) == MANIFEST_SHA256, 'Unexpected source manifest')
            m = json.loads(raw)
            s = m['selection']
            check(s['mode'] == 'fresh_group_v1' and s['requested_count'] == 3000
                  and not s['imrad_only'] and len(s['history']) == 13
                  and (s['historical_groups'], s['protected_groups'], s['blocked_groups'])
                  == (2209, 1814, 3948), 'Wrong source history')
            _validate(m['documents'])
        fresh.admit(root, archive, SHA256, DESIGN)
        _accepted(root)


def _split(rows, roles):
    cells = defaultdict(list)
    for d in rows:
        cells[d['lang'], d['quintile'], roles[d['source_id']]['role']].append(d)
    chunks = [[] for _ in BLOCKS]
    for (lang, q, role), cell in sorted(cells.items()):
        size = PER_CELL[role]
        check(len(cell) == len(BLOCKS) * size, 'Role or quintile imbalance')
        ordered = sorted(cell, key=lambda d: _rank('assign', d))
        for i, chunk in enumerate(chunks):
            chunk.extend(ordered[i*size:(i+1)*size])
    expected = {(lang, q, role): count for lang in DESIGN.expected for q in range(1, 6)
                for role, count in PER_CELL.items()}
    for chunk in chunks:
        check(Counter((d['lang'], d['quintile'], roles[d['source_id']]['role']) for d in chunk)
              == expected, 'Wrong subblock cells')
    for group in (chunks[:15], chunks[15:]):
        check(Counter(d['lang'] for part in group for d in part) == {'ru': 750, 'en': 750},
              'Wrong scientific group')
    check(Counter(d['source_id'] for chunk in chunks for d in chunk) == Counter(roles.keys()),
          'Assignment loss or repetition')
    return chunks


def panels(root: Path) -> list[str]:
    """Create 30 reproducible 50+50 panels, b01–b15 and b16–b30, excluding the pilot."""
    with lock(root / 'checks' / (PANEL + '-blocks.lock')):
        rows, roles = _accepted(root)
        chunks = _split(rows, roles)
        digests = {}
        for i, (name, chunk) in enumerate(zip(BLOCKS, chunks, strict=True)):
            digests[name] = _write(root, PANEL, name, chunk,
                                   dict(pilot=False, scientific_group=1+i//15, block=i+1,
                                        per_language_quintile=PER_CELL,
                                        assignment='SHA256(canonical([package,seed,assign,source_id]))'))
        fresh.write_once(root / 'checks' / (PANEL + '-blocks.json'),
                         fresh.serialize(dict(package_sha256=SHA256, manifests=digests,
                                              groups=[BLOCKS[:15], BLOCKS[15:]])))
    return list(BLOCKS)
