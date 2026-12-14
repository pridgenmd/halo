"""Assemble verified native episode outputs into the three component training inputs."""
import argparse
import base64
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEEDS = (183202,183203,183204,183205,183206,194301)
PICKUPS = (872311,872312,872313)
STAGES = ('exchange','no-exchange','shared-pickup')


def read(path):
    return [json.loads(row) for row in path.read_bytes().splitlines()]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def assemble(blocks, pickups, out):
    out.mkdir(parents=True, exist_ok=False)
    exchange = ROOT/'live_cpu_s960/block_handoff/live_grpo/reviewed_text'
    heldout = set()
    for panel in ('needle/holdout.json','needle_transfer/low-dose-holdout.json'):
        heldout.update(json.loads((HERE.parent/panel).read_bytes())['seeds'])
    direct = json.loads((HERE.parent/'needle_transfer/poke-verification.json').read_bytes())['scripted_examples']
    heldout.update(e['replay']['seed'] for e in direct.values())
    if heldout.intersection(PICKUPS):
        raise ValueError('Pickup training overlaps a target family')
    family_counts = Counter(r['seed'] for r in read(exchange/'provenance.jsonl'))
    cohorts = {}
    for stage in STAGES:
        folder = out/stage
        folder.mkdir()
        episodes = []
        if stage=='exchange':
            for filename in ('messages.jsonl','provenance.jsonl'):
                shutil.copyfile(exchange/filename,folder/filename)
            for seed in SEEDS:
                episodes.append(dict(seed=seed,decisions=family_counts[seed]))
        else:
            with (folder/'messages.jsonl').open('xb') as data:
                for seed in (SEEDS if stage=='no-exchange' else PICKUPS):
                    for psm in ((None,) if stage=='no-exchange' else (1,2)):
                        src = blocks/f'block-{seed}' if psm is None else pickups/f'pick-{seed}-{psm}'
                        name = str(seed) if psm is None else f'{seed}-psm{psm}'
                        dst = folder/name
                        dst.mkdir()
                        grade = json.loads((src/'grade.json').read_bytes())
                        rows = read(src/'messages.jsonl')
                        data.write((src/'messages.jsonl').read_bytes())
                        evidence = ['grade.json']
                        entry = dict(seed=seed,decisions=len(rows))
                        if psm is None:
                            evidence.extend(['provenance.jsonl','trajectory.npz'])
                            if len(rows)!=family_counts[seed] or any('PSM1 keeps the block' not in r['messages'][0]['content'] for r in rows):
                                raise ValueError('Block control count or task mismatch')
                        else:
                            evidence.append('trajectory.json')
                            entry['psm']=psm
                            for row, transition in zip(rows,json.loads((src/'trajectory.json').read_bytes()),strict=True):
                                sys,user,assistant=row['messages']
                                png=base64.b64decode(user['content'][1]['image_url']['url'].split(',',1)[1],validate=True)
                                if (sha256(png).hexdigest()!=transition['image_sha256'] or json.loads(assistant['content'])!=transition['action']
                                        or f'Use PSM{psm} alone' not in sys['content']):
                                    raise ValueError('Pickup view, command or role mismatch')
                        if seed!=grade['seed']:
                            raise ValueError('Wrong episode')
                        for filename in evidence:
                            shutil.copyfile(src/filename,dst/filename)
                        entry['evidence'] = {f'{name}/{f}':digest(dst/f) for f in evidence}
                        episodes.append(entry)
        path=folder/'messages.jsonl'
        cohorts[stage]=dict(path=f'{stage}/messages.jsonl',sha256=digest(path),decisions=len(read(path)),episodes=episodes)
    if [cohorts[s]['decisions'] for s in STAGES] != [84,84,254]:
        raise ValueError('Unexpected curriculum size')
    manifest=dict(stages=cohorts, branches={s:[s,'shared-pickup'] for s in STAGES[:2]})
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for arg in ('blocks','pickups','out'):cli.add_argument(arg,type=Path)
    args=cli.parse_args();assemble(args.blocks,args.pickups,args.out)
