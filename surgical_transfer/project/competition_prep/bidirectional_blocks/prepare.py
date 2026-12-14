"""Build image-ready second-arm data or a direction-balanced dataset from a returned block review."""
from collections import Counter
import argparse
import base64
import json
from pathlib import Path
from zipfile import ZipFile

from competition_prep.components.stage import SEEDS, ROOT, digest, read
from competition_prep.training.recipes import write
from competition_prep.training.study import new_plan
from hashlib import sha256

HERE = Path(__file__).resolve().parent
SOLO = 'solo-psm2'
BOTH = 'blocks-both-ways'


def encode(obj):
    return json.dumps(obj,separators=(',',':'),allow_nan=False)


def complete(folder, stage, counts, **extra):
    path = folder/'messages.jsonl'
    if sum(counts.values()) != len(read(path)):
        raise ValueError('Mismatch between provenance and training rows')
    write(folder/'manifest.json',dict(stage=stage, decisions=sum(counts.values()), by_family=counts,
                                     messages_sha256=digest(path), **extra))


def solo(out, archive):
    expected = 'b8154a41cd0338755c37c7e01d4a76fc4b4dc0a0728e359652edb9bdd44d7201'
    if digest(archive)!=expected:
        raise ValueError('Unexpected reviewed source')
    counts=Counter()
    prompt = ('Use PSM2 to lift the red block, carry it to the requested peg, lower it onto support, '
              'open and withdraw. PSM1 is parked. Return only [dx,dy,dz,dyaw,jaw] for PSM2 for the next '
              '0.2 seconds. One translation unit is 10 world mm and one yaw unit is 30 degrees. Each '
              'control is in [-1,1]. A negative jaw command closes the grasper and a positive value opens it.')
    with new_plan(out) as folder, ZipFile(archive) as z:
        sources=z.read('psm2/sources.jsonl')
        (folder/'sources.jsonl').write_bytes(sources)
        with (folder/'messages.jsonl').open('x') as stream:
            for raw,source in zip(z.open('psm2/decisions.jsonl'),sources.splitlines(),strict=True):
                row, key=json.loads(raw), json.loads(source)
                obs=row['observation']
                png=z.read(obs.pop('rgb'))
                if sha256(png).hexdigest()!=key['png_sha256'] or obs['active_arm']!='PSM2' or len(row['action'])!=5:
                    raise ValueError('Mismatched camera, arm or command')
                uri='data:image/png;base64,'+base64.b64encode(png).decode()
                user=[dict(type='text',text=encode(obs)),dict(type='image_url',image_url=dict(url=uri))]
                msgs=[dict(role='system',content=prompt),dict(role='user',content=user),
                      dict(role='assistant',content=encode(row['action']))]
                stream.write(encode(dict(messages=msgs))+'\n')
                counts[key['seed']]+=1
        if sum(counts.values())!=552 or len(counts)!=6:
            raise ValueError('Incomplete reviewed second-arm cohort')
        complete(folder,SOLO,counts,source_archive_sha256=expected)


def both(out, review_path, rehearsal=False, coordinated=False):
    decision = {} if rehearsal else json.loads(review_path.read_bytes())
    if not rehearsal:
        packet = decision.get('packet')
        if packet not in ('reverse-block-review-v1', 'coordinated-reverse-block-v2'):
            raise ValueError('Unexpected review')
        if coordinated and packet != 'coordinated-reverse-block-v2':
            raise ValueError('Select a review for the coordinated trajectories')
        coordinated = packet == 'coordinated-reverse-block-v2'
    cases = HERE/('coordinated/cases' if coordinated else 'reverse-cases')
    forward = ROOT/'competition_prep/components/data/exchange'
    original = ROOT/'competition_prep/components/data/manifest.json'
    if digest(forward/'messages.jsonl')!=json.loads(original.read_bytes())['stages']['exchange']['sha256']:
        raise ValueError('Forward exchange cohort changed')
    accepted=set()
    for seed in SEEDS:
        f=cases/str(seed)
        receipt=json.loads((f/'receipt.json').read_bytes())
        if not receipt['physics_pass'] or any(digest(f/name)!=h for name,h in receipt['files'].items()):
            raise ValueError('Changed reverse exchange evidence')
        if rehearsal:
            accepted.add(seed)
            continue
        answer=decision['cases'][str(seed)]
        if answer['clip_sha256']!=receipt['files']['review.mp4'] or answer['use'] not in ('use','omit','unclear'):
            raise ValueError('Incomplete or mismatched returned grade')
        if coordinated and (answer.get('motion') not in ('good','revise','unclear')
                            or answer.get('bite') not in ('good','shallow','unclear')):
            raise ValueError('Missing coordinated motion or receiving grip judgment')
        if answer['use']=='use':
            accepted.add(seed)
    if not accepted:
        raise ValueError('No selected reverse examples')
    review_hash = None if rehearsal else digest(review_path)
    action_review = None
    if coordinated and not rehearsal:
        timing = json.loads((HERE/'coordinated/case-5-timing.json').read_bytes())
        if timing['review_sha256'] == review_hash:
            case = cases/str(timing['seed'])
            if digest(case/'trace.npz') != timing['trace_sha256'] or digest(case/'review.mp4') != timing['film_sha256']:
                raise ValueError('Clearance evidence belongs to a different trajectory')
            action_review = timing
    counts=Counter()
    direction=Counter()
    with new_plan(out) as dest:
        with (dest/'messages.jsonl').open('x') as data, (dest/'sources.jsonl').open('x') as ledger:
            def append(row,source,seed,lane):
                data.write(encode(row)+'\n')
                ledger.write(encode(dict(source=source,seed=seed,direction=lane))+'\n')
                counts[seed]+=1
                direction[lane]+=1
            for row,source in zip(read(forward/'messages.jsonl'),read(forward/'provenance.jsonl'),strict=True):
                if source['seed'] in accepted:
                    append(row,source,source['seed'],'PSM1-to-PSM2')
            for seed in sorted(accepted):
                f=cases/str(seed)
                for row,source in zip(read(f/'decisions.jsonl'),read(f/'sources.jsonl'),strict=True):
                    if action_review and seed == action_review['seed']:
                        if source['tick'] == action_review['exclude_tick']:
                            continue
                        if source['tick'] == action_review['include_tick']:
                            source = dict(source, selected=True, originally_selected=False,
                                          selection_basis='donor jaws clear during receiver carry')
                    if source['selected']:
                        append(row,source,seed,'PSM2-to-PSM1')
        if direction['PSM1-to-PSM2']!=direction['PSM2-to-PSM1']:
            raise ValueError('Direction imbalance')
        if not rehearsal:
            (dest/'surgeon-review.json').write_bytes(review_path.read_bytes())
        complete(dest,BOTH,counts,by_direction=direction,rehearsal=rehearsal,
                 reverse_collection=cases.relative_to(HERE).as_posix(),
                 review_sha256=review_hash,
                 **({'action_selection': {k: action_review[k] for k in ('seed','exclude_tick','include_tick','reason')}}
                    if action_review else {}))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest='mode',required=True)
    one=sub.add_parser('solo');one.add_argument('out',type=Path)
    one.add_argument('--source',type=Path,default=ROOT/'gpu_prep_s960/handoff/competition_data/s960-reviewed-inputs.zip')
    two=sub.add_parser('both');two.add_argument('out',type=Path)
    two.add_argument('--coordinated',action='store_true',help='Select revised concurrent-arm tapes for rehearsal')
    group=two.add_mutually_exclusive_group(required=True)
    group.add_argument('--review',type=Path);group.add_argument('--rehearsal',action='store_true')
    args=cli.parse_args()
    if args.mode=='solo':solo(args.out.resolve(),args.source)
    else:both(args.out.resolve(),args.review,args.rehearsal,args.coordinated)
