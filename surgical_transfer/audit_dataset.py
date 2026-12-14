"""Audit materialized training inputs without loading the simulator or running a model."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import struct
import sys

import pyarrow as pa
import pyarrow.parquet as pq

from data import digest, HERE, PROJECT
from autonomous.teacher import reject_overlapping_seeds
from autonomous.codec import ActionFormatError, parse_action_chunk


def key(r):
    return r['seed'], r['step'], r['fork_kind']


def verify_fork(row, record):
    chosen, rejected = [json.loads(row[name][0]['content']) for name in ('chosen', 'rejected')]
    a = chosen.pop('actions')
    b = rejected.pop('actions')
    assert chosen == rejected and len(a) == len(b)
    differences = [(t, j, y-x) for t, (s, r) in enumerate(zip(a, b, strict=True), row['step'])
                   for j, (x, y) in enumerate(zip(s, r, strict=True)) if x != y]
    channel = int(row['fork_kind'].rsplit('_', 1)[-1])
    assert channel in (5, 7, 8) and differences == [(record['changed_step'], channel, record['delta'])]
    assert record['rejected']['handoff'] and not record['rejected']['keep']
    assert not -5 <= record['rejected']['away'] <= 30
    assert -5 <= record['chosen']['away_deg'] <= 30


def validate_png(views):
    assert len(views) == 2
    image_id = sha256()
    for view in views:
        b = view['bytes']
        assert b[:8] == b'\x89PNG\r\n\x1a\n' and struct.unpack('>II', b[16:24]) == (640, 480)
        name = view['path'] or ''
        assert name == Path(name).name and '\\' not in name
        image_id.update(sha256(b).digest())
    return image_id.digest()


def audit(folder):
    if not __debug__:
        raise RuntimeError('Audit needs assertions enabled')
    gen = HERE / 'data_generation'
    original = json.loads((gen / 'input_audit.json').read_bytes())['files']
    selected = {k: v for k, v in original.items() if k.startswith(('shards/', 'datasets/v12_3_stage3c_smpo_arrow/'))}
    assert len(selected) == 23
    for name, meta in selected.items():
        assert digest(folder / name) == meta['sha256']
    assert {str(p.relative_to(folder)) for p in (folder/'shards').rglob('*.parquet')} == {
        k for k in selected if k.endswith('.parquet')}
    logs = [json.loads(line) for line in (folder/'matched_grip_audit.jsonl').read_bytes().splitlines()]
    assert digest(folder / 'matched_grip_audit.jsonl') == '86589cdccc011dfb79c0c2f8f6348773df78b5a2d2fc205a0faf22e00150e2e6'
    records = {key(r): r for r in logs}
    assert len(records) == len(logs)
    expected = {'sft_train': (17209, 1200), 'sft_validation': (566, 36),
                'preference_train': (1378, 524), 'preference_validation': (83, 34)}
    images, seeds, counts, fixed = {}, {}, Counter(), Counter()
    invalid = Counter()
    for name, (total, unique) in expected.items():
        images[name], seeds[name] = set(), set()
        kind, split = name.split('_')
        sources = (sorted((folder/'shards').glob(f'*/sft_{split}_*.parquet')) if kind == 'sft'
                   else sorted((folder/'datasets/v12_3_stage3c_smpo_arrow'/split).glob('*.arrow')))
        for source in sources:
            assert str(source.relative_to(folder)) in selected
            batches = (pq.ParquetFile(source).iter_batches(batch_size=64) if kind == 'sft'
                       else pa.ipc.open_stream(str(source)))
            for batch in batches:
                for row in batch.to_pylist():
                    seeds[name].add(row['seed'])
                    images[name].add(validate_png(row['images']))
                    prompt = json.loads(row['prompt'][1]['content'])
                    assert prompt['task'] == 'needle-handoff-carry-stereo-v3'
                    assert not {'step', 'remaining_steps', 'seed'}.intersection(prompt)
                    completions = [row['prompt'][-1]] if kind == 'sft' else [row[x][0] for x in ('chosen','rejected')]
                    for tag, target in zip(['assistant'] if kind == 'sft' else ['chosen','rejected'], completions, strict=True):
                        assert target['role'] == 'assistant'
                        try:
                            parse_action_chunk(target['content'])
                        except ActionFormatError as e:
                            reason = 'motion out of range' if 'outside [' in str(e) else type(e).__name__
                            invalid[' | '.join((name,tag,row.get('fork_kind',row.get('mode')),reason))] += 1
                    if row.get('fork_kind','').startswith('fixed_jaw_'):
                        verify_fork(row, records.pop(key(row)))
                        fixed[name] += 1
                    counts[name] += 1
        assert (counts[name], len(seeds[name])) == (total, unique)
        reject_overlapping_seeds(seeds[name], PROJECT)
        assert seeds[name].isdisjoint(range(9324001, 9324033))
    assert not records and fixed['preference_train'] == 593
    cross = {}
    for a, b in combinations(expected, 2):
        assert seeds[a].isdisjoint(seeds[b])
        cross[a+' vs '+b] = len(images[a] & images[b])
    return dict(rows=counts, nonparseable_targets=invalid, fixed_jaw=fixed, unique_stereo_byte_pairs={k:len(v) for k,v in images.items()},
                shared_stereo_byte_pairs=cross, reserved_seed_overlap=0)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder', type=Path)
    args = cli.parse_args()
    sys.path.insert(0, str(PROJECT))
    print(json.dumps(audit(args.folder), indent=2))
