"""Fit reviewed PSM2 or bidirectional block data with the same measured component trainer."""
import argparse
import json
from pathlib import Path
import sys

from .prepare import SOLO, BOTH
from competition_prep.components import train as backend
from competition_prep.components.stage import digest, read


def dataset(manifest, ranks, rehearsal=False):
    spec=json.loads(manifest.read_bytes())
    stage=spec['stage']
    if stage not in (SOLO,BOTH) or (spec.get('rehearsal') and not rehearsal):
        raise ValueError('Expected reviewed block training data')
    if stage==BOTH and not spec.get('rehearsal'):
        if digest(manifest.parent/'surgeon-review.json')!=spec['review_sha256']:
            raise ValueError('Returned block review no longer matches the prepared cohort')
    path=manifest.parent/'messages.jsonl'
    if digest(path)!=spec['messages_sha256']:
        raise ValueError('Training rows changed')
    rows=read(path)
    if not rows or len(rows)!=spec['decisions']:
        raise ValueError('Incorrect number of rows')
    if ranks not in (1,2,4) or len(rows)%ranks:
        raise ValueError('Use 1, 2 or 4 ranks dividing this reviewed cohort')
    return path,rows,list(range(len(rows)))


def validate(plan):
    manifest=Path(plan['dataset_manifest'])
    path,rows,indices=dataset(manifest,plan['trainer_ranks'])
    if (plan['stage']!=json.loads(manifest.read_bytes())['stage'] or digest(manifest)!=plan['manifest_sha256']
            or digest(path)!=plan['messages_sha256'] or len(rows)!=plan['unique_decisions']
            or len(rows)!=plan['presentations'] or len(rows)//plan['trainer_ranks']!=plan['optimizer_steps']):
        raise ValueError('The experiment plan no longer matches the data')
    return path,rows,indices


def train():
    backend.train(validate,(SOLO,))


if __name__=='__main__':
    if sys.argv[1:2]==['train']:
        sys.argv.pop(1)
        from halo.entrypoints.script import with_distributed_teardown
        with_distributed_teardown(train)()
    elif sys.argv[1:2]==['coverage']:
        print(json.dumps(backend.coverage(Path(sys.argv[2]),validate),indent=2))
    else:
        cli=argparse.ArgumentParser(description=__doc__)
        cli.add_argument('out',type=Path);cli.add_argument('--base',type=Path,required=True)
        cli.add_argument('--manifest',type=Path,required=True);cli.add_argument('--ranks',type=int,required=True)
        args=cli.parse_args()
        spec=json.loads(args.manifest.read_bytes())
        path,rows,indices=dataset(args.manifest,args.ranks)
        backend.prepare_dataset(args.out,args.base,spec['stage'],args.ranks,path,rows,indices,args.manifest)
